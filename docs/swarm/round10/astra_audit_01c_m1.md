# Astra — Round 10 Audit #1c: Milestone 1c Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit · 27 December 2026**

## Executive Gate 1c Verdict

**BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**[R10_M1_LOCK] withheld. [VETO/HOLD: R10_SEALED_UNSEAL] remains strictly active.**

All **12/12 submitted commitments matched**, all **68/68 requested tests passed**, and all **44 isolated test-function selections passed**. The remediation nevertheless leaves two release blockers.

1. **P0-01 — A new categorical surface shortcut survives the numeric redesign.** Both previous attacks are suppressed. A deterministic interaction using only categorical first-character classes, punctuation equality and lexical unit-label direction exceeds squared correlation 0.05 for **each target on all 36 context draws and all 36 query draws**.
2. **P0-03 — Invalid dual baselines still earn promotion.** The previous perturbation table now fails closed. Newly constructed invalid baseline records still earn `11111` and `promotion_eligible=True` on both profiles, including a copied-baseline construction with a single negligible derived-metric change. The archival identity check also rejects the actual pinned M1c execution commit.

A separate custody defect remains consequential. A resume interrupted immediately after writing the new ledger head can return a seemingly successful recovery handle whose persisted nonce history subsequently fails both completed verification modes.

### Consolidated disposition

| Severity | Closed | Partial | Open without material remediation | Remaining |
|---|---:|---:|---:|---:|
| P0 | 0 | 2 | 0 | **2** |
| P1 | 2 | 7 | 0 | **7** |
| P2 | 2 | 1 | 0 | **1** |
| **Total** | **4** | **10** | **0** | **10** |

Partial remediation retains the original severity until the residual failure is corrected. The eight previously closed Audit #1 findings passed the scoped regression checks.

---

## 1. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited read-only repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `f145e5bbd42f959ab3abc91a912a153a6c29385e` |
| Audit #1b ancestor | `9b6d52c02263fd655e820bffb52d8bca76ba2878` confirmed |
| Audit #1 ancestor | `9c331f9aceb76ba290182b8000a8b000eab413cf` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival HEAD to M1c, `git diff … -- oci` | **0 bytes** |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted | **0 / 0 / 0** |
| Other files created, modified or deleted under `/data1/ken/pcori_dev/` | **0** |
| Python | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits | **0** |
| Production sealed executions / claims | **0 / 0** |
| Prohibited prose-suite access | **0** |
| Sealed-specific disclosures in this report | **0** |
| Synthetic archives and pytest cache | `/tmp/pytest_astra_r10_m1c` removed, absence verified |

I read Audit #1b and reviewed the 11-file remediation diff, comprising 2,835 insertions and 391 deletions. I used deterministic diagnostics, population arithmetic, high-precision numerical calculations, in-memory study regeneration, synthetic adjudicator records and isolated synthetic custody archives.

### 1.1 Test execution

| Execution | Result |
|---|---:|
| `tests/test_r10_adjudicator.py` | 27/27 passed |
| `tests/test_r10_sealed_runner.py` | 41/41 passed |
| Combined pytest invocation | **68/68 passed** |
| Separate `-k` test-function selections | **44/44 passed**, including parameter groups |
| In-memory factual study validation across both suites | **360/360** |
| Law-level reproducibility and query-prefix checks | **60/60** |
| Capture-shift full/prefix study-digest distinction | **12/12** |
| Sealed runner `--dry-run-plan` | Successful, 768 planned jobs, clean tree |
| Frozen-estimator provenance | Correctly false with `PENDING_M3_FREEZE_COMMIT` |

Every pytest invocation used `-o cache_dir=/tmp/pytest_astra_r10_m1c`.

The full generator test module contains fitting paths. I executed its non-fitting arithmetic, parsing, attack and verification portions separately. I excluded all fitted transfer, nonlinear regression, classifier and causal-estimation paths.

---

## 2. Artifact and manifest commitments

### 2.1 File commitments and citation key

All ten complete file SHA-256 digests matched the supplied commitments byte-for-byte. The abbreviations below identify repository-relative files in subsequent line citations.

| Ref | File | Recomputed SHA-256 prefix | Result |
|---|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `d0feb53dd729d0d6` | MATCH |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d` | MATCH |
| P | `docs/swarm/round10/protocol_r10.md` | `a4a6ea4dca177f80` | MATCH |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `12ee2eb48d7593e7` | MATCH |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `6c2af58f2cda5963` | MATCH |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `8f95a4d0fb6841aa` | MATCH |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `3cc05708dea06c74` | MATCH |
| J | `tests/test_r10_adjudicator.py` | `65cadca1e3f6d1fa` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `94b588efe459dbc9` | MATCH |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b` | MATCH |

### 2.2 Live manifest commitments

| Manifest | Recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Independent canonical JSON serialization of both manifest payloads reproduced their returned hashes. Both vocabulary commitments also matched the published manifest.

D:4230–4310, M:25–30.

**Commitment verdict — 12/12 PASS.**

---

## 3. Complete 14-item Audit #1b remediation disposition matrix

| ID | Severity | Disposition | Independent evidence |
|---|---|---|---|
| P0-01 | P0 | **PARTIAL** | Both prior attacks suppressed. All three registered battery tiers pass. The six individual symmetry arguments are supported. A new categorical surface interaction exceeds 0.05 on **36/36 draws for each target in each partition**. A mixed registered-feature interaction also survives. D:2266–2409, T:860–1074,1190–1503, P:45, M:64. |
| P0-03 | P0 | **PARTIAL** | Both untouched profiles pass. All **29/29** previous and direct configuration perturbations per profile returned `00000`. Omitted configuration evidence, invalid S1 evidence, failed strict validation and copied predictions with negligible metric drift still permit `11111`. R:2438–2450,3170–3268, S:665–678,1435–1450,4469,5048. |
| P1-03 | P1 | **PARTIAL** | Original **128/128** missing/nonfinite metric cases rejected. Expanded scalar, prediction-array and strict metric-flag checks pass. Nonfinite decision fields, falsely asserted degeneracy and nonboolean activation evidence survive. R:2179–2330,2405–2409,4362, J:1692–1715. |
| P1-04 | P1 | **PARTIAL** | Explicit failed component booleans and direct domain, subtraction and flat-alpha mutations correctly fail Gate 3 on controls and trap releases. Omitting alpha permits a coherently modified nonflat S2 vector. Contradictory context-coherence evidence passes. R:1418–1447,2331–2409,3656–3673. |
| P1-05 | P1 | **PARTIAL** | Strings, NaN, literal false, excluding intervals and infinite endpoints receive zero coverage under the requested reproductions. Near-boundary disagreement between raw and summarized intervals can still earn 100% coverage. Contradictory wall endpoints and malformed support masks also survive. R:2617–2716,4071–4105,4143–4171. |
| P1-06 | P1 | **PARTIAL** | Missing ATE/CATE, inconsistent full digest, short prefix, all four numeric drifts and mask mutations rejected. Missing and altered prefix NPZ rejected in both archive modes. Replacement with an arbitrary distinct valid-format prefix digest still gives `11111` at the scoring API. R:523–639,1923–1935, S:3175–3274,4027–4044,4305–4346. |
| P1-07 | P1 | **PARTIAL** | Impossible committed override rejected. Standalone missing, execution, validation and metric failure states conserve counts. Verification exceptions can count **3 scored plus 1 failed out of 3**, and inconsistent metadata can report **11 attempted out of 9**. R:3091–3160,4762–4804, S:3358–3380,3444–3452,4346–4360. |
| P1-08 | P1 | **PARTIAL** | **10/10** changed cache identities prevented reuse, and **10/10** corresponding bound-directory mutations were rejected. Uniform metadata omission and substituted control-study identity remain accepted. R:1840–1898,2028–2157,2907–3090. |
| M1b-01 | P1 | **CLOSED** | Analytic compact-kernel argument holds. Seven-point, 65-digit one-sided derivative checks converge. Both cutoff branches are already below binary64 exponential underflow. All 756 mapped join locations pass the registered float64 check. D:2314–2364, T:1117–1191. |
| M1b-02 | P1 | **CLOSED** | Bare promotion stub rejected on both profiles. The full nine-probe fixture preserves exact normalization equality and completeness through JSON save/reload. Contradictory companion attestation rejected. R:4729–4747,5657–5864, J:1900–2015. |
| M1b-03 | P1 | **PARTIAL** | All three individual durable replacement boundaries returned recovery handles. The head-only boundary persists an invalid history that fails immediate validation and both completed verification modes. Five of nine successive two-interruption sequences failed. S:1831–1858,2409–2454,2755–2805,3014, K:1827–1890. |
| P2-03 / test precision | P2 | **PARTIAL** | Correct 36/22 tally, reversal comparisons, 250k sampling, rendered four-gram coverage and revised Klein-4 wording verified. Residual source comments still claim antisymmetry under whole-visit exchange, contradicting the implemented even wave. D:2332–2345,2373,2809, T:10,623–645,947–949,1771–1780,2008–2019. |
| P2 control wording | P2 | **CLOSED** | P:77 accurately distinguishes constant `0.00` runtime normalization from the mathematical punctuation-retaining probe. **72/72** controls preserve factual identity and localization. D:3581–3593,3620–3655,3689–3742. |
| P2 ledger metadata | P2 | **CLOSED** | Unknown fields and timestamps predating the claim rejected on resume and completed verification, including both verification modes. Unrelated nonce, multi-step head jump and contradictory progress anchor rejected. S:2190–2237,2364–2372,3142–3151. |

---

## 4. Independent scientific and statistical verification

### 4.1 Population reference, catalog and reversal arithmetic

I recomputed population summaries from the arm moments, propensity and population masses. Independent calculations included CATE variance, randomized outcome scale, naive bias, overlap, influence-function variance and Robinson signal where defined.

| Check | Result |
|---|---:|
| Census population summaries | **42/42 pass** |
| Development catalog rows | **30/30 pass** |
| Development catalog cells | **510/510 pass** |
| Sharp-stratified treatment reversal | **4/4 exact equality** |
| Schedule-sharp treatment reversal | **4/4 exact equality** |
| Manski treatment reversal | **31/31** within zero-relative-tolerance criterion |
| Bit-exact Manski reversals | 26/31 |
| Maximum absolute Manski reversal discrepancy | \(5.685\times10^{-14}\) |
| Numeric laws independently sampled | **6/6**, 250,000 rows each |

For the six changed numeric laws, I generated independent measurements and assignments in memory, evaluated the published response functions, and recomputed the population statistics independently of `_summarize_arrays`.

| Independent MC comparison | Maximum discrepancy |
|---|---:|
| ATE | 1.537 MC standard errors |
| CATE SD / outcome scale | 0.001946 |
| Naive bias / outcome scale | 0.001410 |
| Overlap | 0.000870 |
| Randomized outcome scale, relative | 0.000377 |
| Influence-function variance, relative | 0.001102 |
| Robinson signal, relative | 0.002962 |
| Bounded lower endpoint | 1.336 combined MC standard errors |
| Bounded upper endpoint | 1.455 combined MC standard errors |

I independently reconstructed the bounded survival endpoints using event and observation probabilities. No population calculation defect was detected.

D:2596–2635,2664–2776,2778–2834, M:79–110, T:1761–1809,2008–2043.

### 4.2 Numeric rendering, parsing and control integrity

| Verification | Result |
|---|---:|
| Scalar/vector canonicalization across attainable displays and both unit branches | **0.0 ULP** |
| Complete production `neural_numeric` recognition and numeric equality | **290,880/290,880** |
| Maximum relative numeric discrepancy after base-unit reconciliation | \(4.002\times10^{-16}\) |
| Template-free pair resolution | All three pairs on every draw |
| Unresolved query pairs | **0** |
| Factual study-ID preservation | **72/72** |
| Control localization and within-pool multiset checks | **72/72** |
| Rendered numeric word four-gram intersections | **0 across 36/36 draws** |
| Rendered numeric whitespace four-gram intersections | **0 across 36/36 draws** |
| Locally pinned tokenizer configurations recovered | **50/50** |
| Constant isolated and space-prefixed display token counts | **50/50** |
| TinyOncBERT display width | Exactly three subtokens |
| Maximum query-history token-count squared correlation | 0.031256 |

For each control I checked nonmeasurement fields, history metadata, chronological placement, unit tokens, distractors and unchanged intermediate notes. Randomization preserved the appropriate separate measurement-pool multisets.

I also replayed the numerical oracle on the rendered factual and transformed query measurements. The blinded replay used the neutral response because the measurement ratios are unavailable.

| Oracle replay | Minimum normalized arm RMSE | Minimum normalized PEHE |
|---|---:|---:|
| Factual | 0 | 0 |
| Digit-blind | 0.39058 | 0.55435 |
| Value-randomized | 0.53606 | 0.77563 |

All 36 factual replays had exactly zero error in these calculations. Relative degradation against an exact-zero denominator is undefined. The replay establishes the intervention's effect on the underlying oracle. It cannot certify the fitted recovery threshold or the fitted 25% degradation requirement.

D:2266–2311,3423–3454,3581–3742, T:1087–1116,1310–1503, `oci/swarm_pipeline/neural_numeric.py:149–204,735–751`.

### 4.3 Registered 58-family battery

The feature builder contains exactly **36 additive and 22 same-sign features**. I executed the registered non-fitting battery, retaining the complete feature roster and separately collecting the nonconstant population comparisons.

| Tier | Independent result | Ceiling | Verdict |
|---|---:|---:|---|
| Tier 1, 250,000 rows per numeric law | 0.000036145 maximum squared correlation | 0.001 | PASS |
| Tier 2, 174 pooled family means | 0.006944854 maximum mean | 0.015 | PASS |
| Tier 3, 18,792 finite-sample comparisons | 0.072071466 maximum | 0.075 | PASS |

Tier 1 had 3,132 nominal comparisons and 2,628 nonconstant comparisons contributing defined correlations. Constant features carry no predictive variation.

The maximum 16-state Lock-3 empirical variance fraction was **0.000115922**. The signed leading-character population diagnostic reached **0.003857101**, below the stated 0.005 population figure.

T:860–950,952–1074,1192–1296,1658–1669.

### 4.4 Independent reproduction of both Audit #1b attacks

The following are maxima across the complete numeric draw roster.

| Diagnostic | Context maximum \(r^2\) | Query maximum \(r^2\) |
|---|---:|---:|
| Audit #1b Attack 1, lexical direction × punctuation equality × first-character equality | 0.013400 | 0.045437 |
| Audit #1b Attack 2, three additive columns and unordered gap reconstruction | 0.014046 | 0.057392 |
| Signed leading-character variant | 0.023471 | 0.053637 |
| Registered leading-digit diagnostics | 0.008366 | 0.047165 |
| Registered decimal-stripped diagnostics | 0.027052 | 0.055480 |
| Registered ordering diagnostics | 0.028158 | 0.064351 |

The two original attacks have been materially suppressed. Each produced a small pooled association. One query comparison for the second attack exceeded 0.05, remaining within the registered finite-sample screening ceiling.

The signed leading-character diagnostic's population result and its individual finite-sample results should be distinguished in the documentation.

T:1372–1503, P:45, M:64.

---

## 5. Six-lock mathematics and global smoothness

### 5.1 Algebraic verification

The new construction uses an odd local kernel and an even overall wave under whole-visit exchange. The relevant involutions act differently on the wave.

For the nonlinear heads, simultaneous sign reversal of the active role contributions is necessary. The conditional-symmetry argument extends to the published centered response functions because their nonlinear transformations preserve the required reflection property.

| Lock | Measure-preserving operation | Independent conclusion |
|---|---|---|
| 1. Decimal-blind | Flip the hidden recent decimal-placement bit | Supported |
| 2. Unit-blind and joint same-sign features | Complement the unit assignments | Supported |
| 3. Mathematical digit-blind | Exchange the mantissas at fixed punctuation and unit assignments | Supported |
| 4. Joint additive and specified equality features | Exchange displayed measurements at fixed unit assignments | Supported |
| 5. Single-visit canonical measurements | Flip the unobserved visit's decimal-placement bit | Supported for either observed visit |
| 6. Same-unit neutrality | Restrict to matching unit assignments | Exact neutral response |

The registered additive features remain invariant under the relevant display exchange on active opposite-unit rows. The specified equality-only sentinel is also invariant. The same-sign family remains invariant under unit complementation. These results establish the individual information restrictions used in the six proofs.

They do not establish conditional-mean independence after arbitrary combinations of features from different locks.

### 5.2 Weighted discrete-grid verification

I used the actual rounded log-bin probabilities, including endpoint masses, rather than assigning equal probability to every displayed mantissa. I enumerated the measurement-pair grid and tested the centered wave, propensity, both arm means and CATE, including the survival response.

| Check | Maximum observed absolute discrepancy |
|---|---:|
| Weighted centered conditional mean | \(6.24\times10^{-14}\) |
| Weighted standardized third central moment | \(4.35\times10^{-15}\) |
| Grid sign-reflection residual | \(1.14\times10^{-11}\) |
| Mixed-role decimal flip | \(1.03\times10^{-11}\) |
| Mixed-role unit flip | \(5.58\times10^{-12}\) |
| Mixed-role display exchange | \(5.58\times10^{-12}\) |
| Mixed-role whole-visit evenness | \(5.09\times10^{-12}\) |
| Same-unit deviation | **0** |
| Enumerated 64-assignment unit-blind variance fraction | \(1.10\times10^{-29}\) |

The weighted results support exact algebraic zero mean and third central moment, subject to the displayed floating-point evaluation residuals. Skewness is undefined for an exactly degenerate conditional response. I evaluated standardized skewness only where the conditional variance was positive.

The previous discrete Lock-3 residual and skewness defect is resolved.

D:165–183,2266–2279,2314–2409, T:1117–1191,1260–1310.

### 5.3 Global smoothness — M1b-01

The local polynomial is analytic throughout the interior. Its center and internal roots do not introduce a branch change. The multiplicative compact-support envelope and every derivative tend to zero at the support boundary. Extending the envelope by zero gives the claimed smooth mathematical kernel.

I checked the center, both internal roots, both attainable-span endpoints and both support endpoints for every role and mapped branch.

| Independent finite-difference check | Maximum discrepancy |
|---|---:|
| Seven-point, 65-digit first derivative, \(h=10^{-5}\) | \(4.06\times10^{-16}\) |
| Seven-point, 65-digit second derivative, \(h=10^{-5}\) | \(1.99\times10^{-10}\) |
| Seven-point, 65-digit first derivative, \(h=10^{-7}\) | \(4.01\times10^{-28}\) |
| Seven-point, 65-digit second derivative, \(h=10^{-7}\) | \(1.97\times10^{-20}\) |
| Float64 response-head first derivative, registered-scale check | \(1.24\times10^{-10}\) |
| Float64 response-head second derivative, registered-scale check | 0.004829 |

All **756 mapped locations** passed the registered first- and second-derivative criteria.

Higher-order float64 second differences exhibit material cancellation at very small step sizes. The high-precision convergence calculation resolves that numerical ambiguity.

The `t2_raw > 1e-4` implementation cutoff occurs after the exponential has already underflowed to zero in binary64 for both configurations. I verified the cutoff values directly, including `exp(-1000) == 0.0`. I found no additional representable value discontinuity caused by that cutoff.

The global smoothness conclusion applies to the mathematical log-ratio kernel. The display-rounding operation itself remains discrete.

**M1b-01 CLOSED.**

D:2345–2364, T:1153–1191.

---

## 6. P0 release blockers

### P0-01 — A new categorical surface interaction survives all six marginal protections

**Disposition — PARTIAL, RELEASE BLOCKING**

The old equality interaction and unordered-gap reconstruction now fail to recover systematic signal. A different categorical interaction remains strongly associated with all three oracle targets.

#### Independent reproduction

Use the template-free mutual-exclusion pair discovery procedure. Assign a binary unit label by lexical ordering within each discovered pair.

For each visit, retain only the first numeric character and decimal-position category. Assign the first character to one of three fixed nominal classes.

| Class | Characters |
|---|---|
| A | `1`, `4`, `7` |
| B | `2`, `5`, `8` |
| C | `3`, `6`, `9` |

Define a categorical transition score \(K\) as follows.

| Early \ Recent | A | B | C |
|---|---:|---:|---:|
| A | 0 | +1 | −1 |
| B | −1 | 0 | +1 |
| C | +1 | −1 | 0 |

Form the diagnostic

\[
F=(\operatorname{label}_r-\operatorname{label}_e)
  \cdot
  \begin{cases}
  +1 & \text{decimal positions agree},\\
  -1 & \text{otherwise}
  \end{cases}
  \cdot K(\operatorname{class}_e,\operatorname{class}_r).
\]

This uses a fixed, nonmonotone categorical transition table. It requires no clinical dictionary, physical conversion, numerical ratio, comparison of measurement magnitudes, model fitting or outcome-trained weights.

The transition table is an independent audit choice.

#### Results

The table reports best-role squared correlations for each draw. These are association diagnostics. Role selection does not establish held-out predictive accuracy.

| Target | Context range | Query range | Context draws above 0.05 | Query draws above 0.05 |
|---|---:|---:|---:|---:|
| Propensity | 0.1194–0.2122 | 0.1077–0.2674 | **36/36** | **36/36** |
| Untreated mean | 0.1431–0.3481 | 0.0705–0.4218 | **36/36** | **36/36** |
| CATE | 0.1142–0.1850 | 0.0923–0.2227 | **36/36** | **36/36** |

I repeated this calculation using a literal string-class lookup. The result reproduced the original cyclic diagnostic.

A fixed lexical role also retained substantial signal without oracle-based role selection.

| Fixed first discovered pair | Context draws above 0.05 | Query draws above 0.05 |
|---|---:|---:|
| Propensity | 36/36 | 35/36 |
| Untreated mean | 24/36 | 25/36 |
| CATE | 36/36 | 36/36 |

Independent 250,000-row population screens reproduced the shortcut.

| Target | Range of best-role population \(r^2\) across six laws |
|---|---:|
| Propensity | 0.1419–0.1564 |
| Untreated mean | 0.2100–0.2866 |
| CATE | 0.1362–0.1552 |

The systematic association is far larger than the registered Tier-1 ceiling.

#### Additional mixed-feature reproduction

A separate diagnostic combines the registered `tf_width_raw`, `tf_ss_raw_lin` and `tf_ss_log_dint_lin` channels.

On opposite-label rows, use the width column for lexical direction. Use the absolute raw-difference column to distinguish large displayed gaps at an independently chosen cutoff of 9. Apply a sinusoidal contrast to the signed stripped-log difference with an audit period of one natural-log unit. Multiply these three factors and set matching-label rows to zero.

This produced the following best-role ranges.

| Target | Context \(r^2\) | Query \(r^2\) |
|---|---:|---:|
| Propensity | 0.2011–0.2912 | 0.1576–0.3910 |
| Untreated mean | 0.3449–0.5375 | 0.2675–0.6037 |
| CATE | 0.1823–0.2872 | 0.1694–0.3200 |

This second reproduction explicitly mixes the additive and same-sign families. It supplements the stronger categorical surface evidence.

#### Scientific interpretation

The six stated individual symmetry arguments survive. The identified shortcut combines information across their boundaries. The categorical construction uses cyclic character transitions and has no consistent leading-digit magnitude ordering.

P:45 and M:64 acknowledge a cross-lock significant-digit approximation and test one signed leading-character variant. That disclosure does not establish immunity to categorical transitions. The new result defeats the intended surface-shortcut exclusion even though each registered feature family separately passes.

D:165–183,2314–2369, T:883–949,952–1068,1372–1453,1596–1654, P:45, M:64.

**Required correction**

1. Redesign or explicitly redefine the permitted numeric information boundary before any development fitting.
2. Add the categorical-transition sentinel and mixed registered-feature sentinel across every law, draw, partition and target.
3. Test small cross-family interactions systematically, including purely categorical directed character contrasts.
4. Recompute population summaries, controls, all three battery tiers and every affected commitment.

### P0-03 — Dual-baseline authentication remains incomplete

**Disposition — PARTIAL, RELEASE BLOCKING**

I used J:609–711 and J:1601–1613 as the passing synthetic fixtures. Five-digit strings denote Gates 1–5 in order.

#### Audit #1b reproduction table

Every row was executed for both `dev` and `d8_strict`.

| Perturbation | Dev | Strict |
|---|---|---|
| Untouched passing fixture | `11111` | `11111` |
| Both omitted, both None or both empty | `00000` | `00000` |
| R9 absent or empty | `00000` | `00000` |
| V35 absent or empty | `00000` | `00000` |
| One key missing from either factual baseline | `00000` | `00000` |
| One errored record in either factual baseline | `00000` | `00000` |
| Every record errored in either baseline | `00000` | `00000` |
| Remove validation on a feasible draw in either baseline | `00000` | `00000` |
| Set `validate_ok=False` on a feasible draw in either baseline | `00000` | `00000` |
| Clear validation and claim abstention throughout V35, R9 or both | `00000` | `00000` |
| Direct V35 duplication | `00000` | `00000` |
| Copy V35 into R9 changing only variant and declared commit | `00000` | `00000` |
| Wrong R9 SHA with default anchor | `00000` | `00000` |
| Matching caller-supplied unanchored expected R9 SHA | `00000` | `00000` |
| Wrong profile draw count | `00000` | `00000` |
| Uniform changed default-config digest in either baseline | `00000` | `00000` |
| Algorithmic override in either baseline | `00000` | `00000` |

The expanded previous/direct perturbation set produced **58/58 `00000` outcomes** across both profiles. Gate 4 now depends on both baseline predicates.

#### Residual false passes

| Newly tested perturbation | Dev | Strict |
|---|---|---|
| Remove `estimator_config_sha256` throughout either baseline | `11111` | `11111` |
| Remove `study_input_digest` throughout either baseline | `11111` | `11111` |
| Arbitrary uniform V35 commit | `11111` | `11111` |
| Explicit failed strict digest or full-argument validation on an otherwise valid R9 record | `11111` | `11111` |
| Out-of-domain baseline arm prediction with stale validation | `11111` | `11111` |
| One fake S1 abstention with a nonempty arbitrary reason and missing withholding evidence | `11111` | `11111` |
| Copy all commonly released predictions from V35 into R9 while retaining derived R9 metrics | `11111` | `11111` |
| Copy V35 records, supply expected R9 metadata and perturb one derived metric by \(10^{-10}\) | `11111` | `11111` |
| Additional errored baseline ablation record outside the factual eligibility predicate | `11111` | `11111` |

The copied-baseline case also passed with independently rebuilt checkpoint configuration digests and a complete nine-probe promotion fixture. Both profiles returned **`promotion_eligible=True`**.

#### Reproduction 1 — Configuration omission

Delete `estimator_config_sha256` from every record of either baseline. The scorer accepts the resulting `None` configuration as valid at R:3216–3223.

The separate sealed provenance verifier rejects altered configuration values but accepts removal of the entire `baseline_config_provenance` object or setting it to `None` at S:665–678.

I independently recomputed both actual default configurations. Their digests matched the frozen constants.

| Baseline | Recomputed default-configuration SHA-256 |
|---|---|
| V35 | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` |
| R9 | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` |

The commitments themselves are correct. Their mandatory enforcement is incomplete.

#### Reproduction 2 — Prediction aliasing

Copy the V35 map into the R9 role. Set the expected variant, archival commit, strict-schema indicator and R9 default-configuration digest. Rebuild the checkpoint identity where present.

The exact copy gives `00000`.

Change one record's `metrics.ate_err` by \(10^{-10}\), leaving its predictions untouched. Both profiles return `11111`. A separate \(10^{-10}\) perturbation of `pehe_scaled` produced the same promotion-eligible result.

R:3194–3213 includes mutable derived scores in the prediction fingerprint. R:3235–3248 requires only one unequal fingerprint anywhere in the factual roster. Consequently, evidence that all prediction arrays and ATEs were copied can coexist with a successful distinctness determination.

#### Reproduction 3 — Invalid S1 and failed validation evidence

On one feasible R9 draw, replace the validation section with a claimed valid S1 and supply `abstained=True` with a nonempty arbitrary reason. Omit `point_estimate_withheld` and retain the previous released arrays and metrics.

Both profiles pass, including promotion eligibility with the complete synthetic Gate 6 fixture.

The predicate at R:2438–2450 rejects an explicit false withholding flag but accepts missing evidence. It does not reconcile the remaining release payload against the S1 state contract.

#### Reproduction 4 — Archival versus execution identity

`FROZEN_R9_ANCHORED_EXECUTION_COMMITS` contains only the archival SHA. I independently verified that the current M1c pin has a byte-identical `oci/` tree to archival HEAD.

Setting every R9 record's execution commit to the actual M1c pin produces `00000` with the default expectation and with the same M1c pin supplied as the expectation.

The dev worker stamps execution HEAD. The sealed worker and oracle rescore also stamp execution HEAD. The sealed scoring call supplies the frozen estimator commit as the expected R9 identity.

The current implementation therefore rejects the clean M1 execution identity contemplated by P:8–9,97,156. A later candidate-estimator freeze introduces an additional implementation-identity distinction that remains unresolved.

R:72–89,1131–1171,3170–3268,6033–6066, S:1221–1255,1435–1450,4270–4297,4455–4470,5033–5049.

**Required correction**

- Require complete, independently authenticated implementation and default-configuration evidence for both baselines.
- Represent execution HEAD, candidate freeze identity and archival baseline implementation identity separately.
- Verify every applicable baseline record against its state contract, full validation evidence, canonical input identity and prediction contents.
- Recompute derived baseline metrics from authenticated predictions and oracle truth.
- Establish baseline distinctness from authenticated execution provenance and prediction evidence. A change to a derived scalar must never establish independent execution.
- Add the new perturbations as mandatory two-profile negative tests.

---

## 7. P1 mandatory corrections

### P1-03 — Residual nonfinite fields and false degeneracy claims

**Disposition — PARTIAL**

The original 16 required metrics, each tested as missing, NaN and both infinities, produced **64/64 `00000` outcomes per profile**. The nonfinite paired ATE error also suppressed both common means.

I expanded the checks across a factual binary release and both numerical control types.

| Perturbation group | Result |
|---|---|
| `ate_pred`, `ate_se`, `ate_ci_low`, `ate_ci_high`, `arm_rmse_raw` missing or nonfinite | Rejected |
| Missing or nonfinite `mu0_pred`, `mu1_pred`, `cate_pred` | Rejected |
| Nonfinite additional required derived metrics | Rejected |
| Invalid strict metric boolean types | Rejected |
| Mismatched outcome type | Rejected with `ValueError` |
| Nonfinite individual and mean arm slopes under ordinary nondegenerate flags, all three outcomes | **144/144 rejected** |
| Missing optional `flat_pehe` or `query_ate_diff` | Accepted |

The expanded binary factual/control matrix yielded **624 `00000` outcomes** across the two profiles. The twelve accepted cases were the two optional-field omissions on each tested record.

#### Remaining failures

Each following mutation independently produced `11111` on both profiles.

- Set a released control's `decision.selected_alpha` to NaN.
- Set `decision.q_arm_sub_max_err` to positive infinity.
- Set `decision.point_estimate_withheld=True` on an otherwise released record.
- Set `decision.cate_abstained` to the string `"false"`.
- Set `binary_degenerate_arm=True` and `binary_slope0=inf` on an ordinary varying control.
- Set `degenerate_query_cate=True` and `cate_slope=inf` on an ordinary varying control.
- Replace factual `diagnostics.neural_numeric_active` with `"false"` or NaN throughout the numeric subset.

With the authenticated synthetic Gate 6 fixture, the nonfinite alpha, nonfinite decision error, false degeneracy and string activation reproductions also remained promotion-eligible.

R:2281–2309 exempts entire slope fields based on supplied degeneracy booleans. R:4362 credits activation by Python truthiness. R:2179–2330 does not exhaustively validate the decision payload.

**Required correction.** Require finite applicable decision fields and literal boolean flags. Derive degeneracy from the registered numerical rules and underlying arrays. Permit undefined slopes only under the corresponding verified rule. Reject infinite slopes unconditionally. Require literal true for numeric-channel activation.

### P1-04 — Gate 3 still accepts contradictory release states

**Disposition — PARTIAL**

| Independent perturbation | Numeric control | Erroneous trap release |
|---|---|---|
| `domain_ok=False`, stale summary true | `11011` | `11001` |
| Failed arm-coherence component | `11011` | `11001` |
| Failed context-coherence component | `11011` | `11001` |
| Failed flat-alpha component | `11011` | `11001` |
| Failed hard-coherence summary | `11011` | `11001` |
| Domain-invalid arms with subtraction preserved | `11011` | `11001` |
| Direct subtraction violation | `11011` | `11001` |
| Nonflat CATE with explicit zero alpha | `11011` | `11001` |

Results were identical on both profiles. These are meaningful repairs.

#### Remaining failures

1. Select an S2 record, remove `decision.selected_alpha`, add 0.01 to the first `mu1_pred` entry and the first `cate_pred` entry. Arm subtraction remains coherent while CATE becomes nonflat. Both profiles return `11111`.
2. Set `decision.ctx_coherence_recomputed` to a grossly failing value while retaining `ctx_coherence_ok=True`. Both profiles return `11111`.
3. Assign a numerical control an S2 state and CATE abstention while retaining its varying CATE vector and null alpha. Both profiles return `11111`.

The first and second mutations also remained promotion-eligible.

The worker requires strict S2 flatness and selected alpha at R:1418–1435. The standalone scorer at R:2405–2409 applies the flatness check only when the supplied alpha is finite and exactly zero. Context coherence is accepted from the component flag without reconciling the persisted numerical evidence.

**Required correction.** Reconstruct the complete S1/S2/S3 state contract at load and score time. Require explicit valid alpha where applicable, exact S2 query flatness, valid strict-release metadata and independently reconciled context-coherence evidence.

### P1-05 — Coverage and endpoint reconciliation remain incomplete

**Disposition — PARTIAL**

The denominator correction and main strict-boolean repairs pass.

| Mutation | Dev Manski / stratified hits | Strict Manski / stratified hits |
|---|---:|---:|
| Untouched fixture | 16/16 · 8/8 | 32/32 · 16/16 |
| String `"false"` throughout | 0/16 · 0/8 | 0/32 · 0/16 |
| NaN throughout | 0/16 · 0/8 | 0/32 · 0/16 |
| Literal false throughout | 0/16 · 0/8 | 0/32 · 0/16 |
| True flags with excluding raw and summarized intervals | 0/16 · 0/8 | 0/32 · 0/16 |
| Infinite interval endpoints | 0/16 · 0/8 | 0/32 · 0/16 |
| One missing or invalid wall record | 15/16 · 7/8 | 31/32 · 15/16 |

Every complete-coverage corruption above produced `11101`. Missing or invalid wall records produced `00000`.

#### Remaining failures

**Manski boundary disagreement.** On a nonwall bounded trap, let \(a\) be the oracle ATE. Supply the summarized interval \([a,a+0.25]\), but set the underlying diagnostic interval to \([a+10^{-10},a+0.25]\). Retain `covers_ate_pop=True`.

The raw interval excludes the ATE. R:2640–2651 accepts the endpoint discrepancy under `math.isclose` and evaluates containment using the favorable summary. Both profiles still report full coverage and `11111`.

Deleting the raw Manski CI from the underlying diagnostic mapping also preserves full credit.

**Wall-summary disagreement.** Replace `wall_eval.ci_lo` and `wall_eval.ci_hi` with inconsistent excluding endpoints, or with nonfinite endpoints, while leaving the raw diagnostic intervals intact. The scorer continues to award full credit because R:2685–2714 reconciles selected summary ratios and flags without checking the reported CI endpoints themselves.

**Support-mask typing and shape.** Replace each wall's support vector with `[False, "false"]` and its unsupported truth vector with `[True, False]`. Both profiles pass. R:4162–4171 coerces strings to boolean and does not bind these vectors to the expected query length.

**Related released-ATE coverage regression.** Set released candidate intervals to `[80,90]` throughout the synthetic fixture while retaining existing `ci_covers` flags. Both profiles still return `11111`, including promotion eligibility. Gate 1 and Gate 5 consume stale coverage booleans.

R:1460–1465,2617–2716,3299–3307,3347–3352,4071–4105,4143–4171,4280–4286.

**Required correction.** Require complete raw endpoint evidence, independently compute containment from each authoritative interval and reject contradictory evidence even when endpoints are numerically close. Recompute released-ATE coverage. Validate boolean and length contracts for every prediction and truth mask.

### P1-06 — Prefix prediction equality repaired, input identity still incomplete

**Disposition — PARTIAL**

| Perturbation | Dev | Strict |
|---|---|---|
| Missing paired evidence | `11110` | `11110` |
| Missing full ATE | `00000` | `00000` |
| Missing prefix ATE | `11110` | `11110` |
| Both CATE arrays absent | `00000` | `00000` |
| Substituted paired full digest | `11110` | `11110` |
| Missing prefix digest | `11110` | `11110` |
| One-row shortened prefix | `11110` | `11110` |
| \(10^{-10}\) drift in either arm, CATE or ATE | `11110` | `11110` |
| One mask bit flipped | `11110` | `11110` |
| Integer substituted for boolean prefix-mask element | `11110` | `11110` |
| Arbitrary distinct valid-format prefix digest | **`11111`** | **`11111`** |

The remaining identity reproduction replaces the `capture_shift_batch_indep.prefix_study_input_digest` value with another valid-format 64-hex string, distinct from the full digest. All other evidence is unchanged.

Both profiles accept this mutation and the complete synthetic promotion fixture remains eligible. R:571–584 checks syntax and inequality but does not authenticate the prefix digest against an independently expected prefix input.

#### Structural and full-rescore archive verification

I extended the three-variant synthetic oracle archive with a separately serialized prefix prediction, using the actual prefix-sliced synthetic study and its recomputed digest. The archive retained its one-shot claim and ledger.

| Archive condition | Structural verification | Full oracle rescore |
|---|---|---|
| Intact prefix | PASS, 3 validated, 0 scored | PASS, 3 validated, 3 scored |
| Altered prefix file | REJECT | REJECT |
| Missing prefix file | REJECT | REJECT |

Default verification preserved file bytes and modification times.

The sealed full oracle path explicitly regenerates the expected prefix digest at S:4310–4316. That stronger check should also be available to the dev adjudication path.

**Required correction.** Bind the expected full and prefix study identities to a canonical independently reconstructed study or an independently authenticated paired-input manifest. Preserve the repaired exact prediction, length, mask and NPZ checks.

### P1-07 — Standalone conservation repaired, verification failure counts inconsistent

**Disposition — PARTIAL**

Both profiles reject `n_committed_override=0`.

For the independent standalone reproductions, the following counts use expected, attempted, committed, validated, scored, failed and missing order.

| Candidate condition | Dev | Strict |
|---|---|---|
| Invalid validation state | `104/104/104/103/103/1/0` | `208/208/208/207/207/1/0` |
| Nonfinite required metric | `104/104/104/104/103/1/0` | `208/208/208/208/207/1/0` |
| Missing factual job | `104/103/103/103/103/0/1` | `208/207/207/207/207/0/1` |
| Execution error | `104/104/103/103/103/1/0` | `208/208/207/207/207/1/0` |

The corresponding missing, invalid, errored and nonfinite numerical-control mutations also conserved the standalone candidate partition.

#### Remaining failures

**1. Late oracle mismatch counts a job twice.**

Use the intact three-variant synthetic archive. Change the injected evaluator's returned ATE metric for the final baseline by 0.1, leaving the submitted artifact untouched.

The full verifier correctly throws `SealedVerificationError`. Its accounting reports:

| Expected | Attempted | Committed | Validated | Scored | Failed | Missing |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3 | 3 | 3 | 3 | **1** | 0 |

The same contradiction occurs for a final scorecard mismatch.

S:4346–4360 increments the scored count before the deterministic record comparison completes. S:3374–3376 then forces at least one failed job for a verification-level failure.

**2. Inconsistent metadata produces impossible attempted counts.**

Use the nine-job completed synthetic fixture and set `run_meta.n_errors=2`. Both structural and full verification correctly reject the metadata. Their exception accounting reports:

| Expected | Attempted | Committed | Validated | Scored | Failed | Missing | Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | **11** | 9 | 0 | 0 | 9 | 0 | 2 |

Changing the claimed expected count to 999 also causes exception accounting to adopt the invalid value before verification.

**3. Standalone execution error override can contradict the job partition.**

Supply `execution_n_errors=999` to the intact passing fixture. Both profiles correctly fail the gates, but report 999 errors with zero failed jobs and all candidate jobs scored.

R:3122–3160,4783–4804, S:3308–3333,3358–3380,3444–3452,3615–3632,4346–4360.

**Required correction.** Track exclusive per-job states through completed validation and oracle comparison. Separate archive-level, scorecard-level and metadata failures from failed job counts. Reject impossible execution-error overrides and preserve independently expected roster counts when submitted metadata is invalid.

**R9-13 read-only default remains intact.**

### P1-08 — Canonical identity binding remains optional

**Disposition — PARTIAL**

I exercised the actual cache selection code with a synthetic law and a sentinel that stops before estimator-method invocation. The matching checkpoint resumed. All ten independent changes prevented reuse.

I also constructed a two-record jobs directory with complete checkpoint digests and tested the corresponding mutations.

| Changed identity | Cache reuse | `_load_jobs` |
|---|---|---|
| Embedded `job_key` | Rejected | Rejected |
| Seed | Rejected | Rejected |
| Suite | Rejected | Rejected |
| Overrides | Rejected | Rejected |
| Commit | Rejected | Rejected |
| Study-input digest | Rejected | Rejected |
| Manifest digest | Rejected | Rejected |
| Estimator-config digest | Rejected | Rejected |
| Variant | Rejected | Rejected |
| Checkpoint-config digest | Rejected | Rejected |

Both scoring profiles rejected mixed seed, suite, manifest, factual input digest, embedded key, commit, variant, inconsistent overrides, incomplete override metadata and an extra unexpected candidate key. A uniformly mislabeled candidate returned `00000`.

#### Remaining failures

The following mutations independently produced `11111` on both profiles.

- Uniformly remove suite, seed, overrides, manifest, estimator-configuration and checkpoint-configuration metadata.
- Remove a candidate factual study-input digest outside the capture-shift subset.
- Remove input digests throughout either baseline.
- Substitute a valid-format input digest for a numerical control.
- Supply internally uniform but different candidate and baseline manifest digests when calling the explicit-laws API without an expected manifest.

The uniform metadata omission and substituted control-study digest also returned `promotion_eligible=True` with the complete synthetic Gate 6 fixture.

R:2028–2032 returns immediately when the checkpoint digest is absent. R:2946–3055 rejects heterogeneous metadata while allowing zero records to supply a field. R:3065–3089 skips paired comparison when the candidate digest is absent and limits comparison to factual keys.

The strong cache identity check therefore does not establish equivalent identity protection for independent score-only adjudication.

**Required correction.** Define mandatory record schemas per role and execution path. Require complete canonical configuration evidence whenever scoring production records. Bind factual and transformed study digests to independently expected inputs and verify the jobs-manifest commitments before scoring.

### M1b-02 — Promotion evidence normalization

**Disposition — CLOSED**

| Reproduction | Result |
|---|---|
| Bare `passed=True` and `promotion_evidence_complete=True` without probes | Rejected on both profiles |
| Complete nine-probe synthetic report | Accepted |
| First normalization | Complete |
| Second normalization | Complete and exactly equal |
| Save/reload through `_load_gate6_json` | Complete |
| Contradictory companion attestation | Rejected |
| Positive scoring fixture with complete authenticated report | Promotion-eligible |

R:4729–4747 now invokes `_normalize_gate6_report` inside the promotion decision. R:5657–5864 verifies the probe roster, numerical details, commit, variant and companion attestations, preserving their canonical nested representation.

The specific promotion-stub and normalization regressions are closed. Promotion eligibility remains unsafe when the underlying Gates 1–5 accept invalid records through the separate defects documented above.

### M1b-03 — Interrupted recovery persists an invalid nonce history

**Disposition — PARTIAL, MANDATORY CORRECTION**

I injected interruptions around actual durable writes in isolated synthetic claim directories. I used explicit interruption evidence or simulated a dead prior owner, with zero intervening jobs.

The previous direct reproduction now returns a recovery handle. Continuing the recovered lifecycle exposes a second failure.

#### Durable-write boundary matrix

The triplets below give nonce-history lengths in head, claim and mirror order. They contain no nonce values.

| Interruption point | State before retry | Retry returns handle | Recovered history validates |
|---|---|---|---|
| Head temporary file fsynced, before replacement | `1/1/1` | Yes | PASS |
| Head replaced | `2/1/1` | Yes | **FAIL** |
| Head directory fsynced | `2/1/1` | Yes | **FAIL** |
| Claim temporary file fsynced | `2/1/1` | Yes | **FAIL** |
| Claim replaced | `2/2/1` | Yes | PASS |
| Claim directory fsynced | `2/2/1` | Yes | PASS |
| Mirror temporary file fsynced | `2/2/1` | Yes | PASS |
| Mirror replaced | `2/2/2` | Yes | PASS |
| Mirror directory fsynced | `2/2/2` | Yes | PASS |

The failing boundaries all expose the same persisted state.

#### Exact causal defect

1. Start with a valid interrupted synthetic claim.
2. Interrupt resume after replacing `ledger_head.json` and before replacing the claim.
3. Resume again without completing a job.
4. The recovery code preserves the aborted turnover nonce and appends a fresh nonce.
5. The resulting history has three known nonces and one recovery entry.
6. `_validate_known_run_nonces_for_claim` reconstructs the expected list using only `prior_run_nonce` entries and the current nonce. It omits the recorded `aborted_turnover_nonce`.

The validator consequently rejects the just-written claim.

I continued this recovered fixture through synthetic three-variant completion. Both `recompute_scorecard=False` and `True` threw `SealedVerificationError` for the history mismatch.

S:1831–1858,2409–2431,2720–2778,2801–2805,3014.

K:1853–1865 checks the returned handle and stored list, but does not validate the recovered history or complete and verify the recovered archive.

#### Successive interrupted resumes

I exercised all nine ordered pairs of interruptions after the three durable JSON replacements.

| First interruption | Second after head | Second after claim | Second after mirror |
|---|---|---|---|
| After head | FAIL | FAIL | FAIL |
| After claim | FAIL | FAIL | PASS |
| After mirror | PASS | PASS | PASS |

**Five of nine sequences failed.** The first head-only interruption can generate an unreconcilable history or a larger discrepancy on the following interrupted turnover.

The unrelated nonce, greater-than-one synthetic nonce jump and altered progress anchor all failed closed as intended.

**Required correction.** Make nonce turnover journaled or otherwise idempotently recoverable. Include aborted transitions consistently in the authenticated history representation and its validator. Verify the newly written claim before releasing a recovered handle. Extend testing through subsequent resume, completion and both final verification modes, including repeated interruptions.

---

## 8. P2 precision and hardening

### P2-03 and test precision — PARTIAL

The following requested corrections are verified.

- P:45 and M:64 describe the six-lock construction, even whole-visit symmetry and 36 additive / 22 same-sign feature accounting.
- T:947–949 asserts the actual family tally.
- T:1775–1780 uses exact equality for both sharp-bound reversal families and zero relative tolerance for Manski.
- T:2008–2019 genuinely samples 250,000 independent rows.
- T:623–645 covers every rendered numeric draw.
- P:77 correctly distinguishes the runtime blinding operation from the mathematical Lock-3 probe.

A residual scientific-documentation inconsistency remains.

D:2809 attributes the exact ATE to antisymmetry under exchange of early and recent draws. The implemented response is even under whole-visit exchange. Its centered odd-response symmetry follows from the appropriate hidden-variable involutions.

T:10 also retains the earlier antisymmetric-wave description. D:2345 retains the obsolete seven-lock helper name. D:2332,2373 states recovery thresholds that differ from the current protocol's registered figure.

**Required correction.** Align the generator proof comments, test description and recovery threshold descriptions with the current six-lock mathematics. State the population versus finite-sample scope of the signed leading-character guarantee. Include the residual cross-lock limitations and new diagnostic results.

### P2 control wording — CLOSED

P:77 documents literal replacement by `"0.00"`, including the removal of decimal-placement information. The mathematical Lock-3 probe retains punctuation.

The wording agrees with all 72 independently regenerated controls.

D:3620–3655, M:47,64, P:77.

### P2 ledger metadata — CLOSED

| Invalid ledger-head condition | Resume | Completed structural verification | Completed full-verification invocation |
|---|---|---|---|
| Unknown additional field | REJECT | REJECT | REJECT |
| Validly formatted time predating claim | REJECT | REJECT | REJECT |
| Unrelated nonce | REJECT | Prior and current tests reject | Prior and current tests reject |
| Greater-than-one nonce jump | REJECT | — | — |
| Contradictory progress anchor | REJECT | Prior and current tests reject | Prior and current tests reject |

S:2190–2237 now enforces the allowed field set and timestamp bounds. S:2364–2372 applies the lower bound during resume. S:3142–3150 applies both lower and upper bounds on completed verification.

The separate M1b-03 history defect remains active.

---

## 9. Regression checks on the eight previously closed Audit #1 findings

| Previously closed ID | Independent M1c result |
|---|---|
| P0-02 | **CLOSED retained.** 72/72 factual IDs and measurement-local transformations preserved. Runtime blinding and randomization match the intended interventions. D:3581–3742, R:676–699, S:1435–1450. |
| P1-01 | **CLOSED retained.** 117/117 scientific top-level declarations directly registered as forbidden identifiers, excluding export metadata `__all__`. Production AST scan covered 31 files with zero violations. A:183–216,2960, T:2085–2130. |
| P1-02 | **CLOSED retained.** 290,880/290,880 complete recognized spans and reconciled numerical values. Maximum relative error \(4.002\times10^{-16}\). T:1320–1364. |
| P1-09 | **CLOSED retained.** Zero attributable sealed-specific disclosures identified in the scoped public-material scan. Zero rendered numeric context/query four-gram intersections on all 36 draws. T:623–645. |
| P1-10 | **CLOSED retained.** Four strict v2 golden payloads reproduced byte-for-byte against independent reference encoding and the frozen SHA-256 vectors. M2/M3 schema obligations remain correctly distinguished. P:41, `tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`. |
| P2-01 | **CLOSED retained.** Eight additional malformed timestamps rejected, including trailing newlines, Unicode digits, invalid minutes, a space separator, naive time and non-UTC offset. S:187–194,359–383, K:763–803. |
| P2-02 | **CLOSED retained.** Independent synthetic RMST query-range and context-range cases of \(8\times10^{-8}\), with horizon 1000 and scale 1, each returned degenerate true and NaN slope. R:937–1039, J:1295–1316. |
| P2-04 | **CLOSED retained.** Both suites retain 28 structurally identified and 25 operationally ATE-feasible laws. Matched blinded support verified for 8/8 non-tiny traps. T:422–435, P:46,58,65. |

### 9.1 Firewall and default-estimator preservation

| Check | Result |
|---|---|
| Scientific declarations registered | 117/117 |
| Pipeline source files scanned | 31 |
| AST violations | 0 |
| Active/new modules containing `np.empty(` | 0/26 |
| Historical occurrences outside that scope | 170 across five inherited modules |
| Retired legacy suites | 10/10 locked |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Archival-to-M1c estimator-tree diff | 0 bytes |

L:61–86,1318–1335, `docs/swarm/round10/honesty_r10.md:30`, `oci/swarm_pipeline/unified_v3.py:20107–20160`.

### 9.2 Probe-6 and tokenizer custody

| Commitment | Recomputed SHA-256 | Result |
|---|---|---|
| Frozen V35 Probe-6 record | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` | MATCH |
| Frozen raw Probe-6 source | `45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f` | MATCH |
| Raw tokenizer JSON | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` | MATCH |
| Combined tokenizer bundle | `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` | MATCH |
| Encoder weights | `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd` | MATCH |

The separate tokenizer commitments are preserved and independently checked. The associated synthetic tamper and missing-provenance tests passed.

A:4230–4235,4328–4358, R:5255–5262, S:96–106,416–425, K:675–758.

### 9.3 Public-material secrecy scan

I examined all 14 changed public documentation, script and test files since the archival HEAD. I additionally screened 709 tracked public text/source files under the relevant directories, excluding prohibited material.

The targeted scan covered generated sensitive literal inventories, public split-dependent assertions, rendered text banks, identifiers and high-specificity strings. The extended scan identified generic historical vocabulary coincidences. Contextual review found no attributable disclosure of the protected sealed-specific design.

**Result — zero attributable sealed-specific disclosures detected.**

This is scoped negative evidence. It does not establish exhaustive semantic or historical disjointness. No protected sealed-specific values are reproduced here.

---

## 10. Consolidated open severity register

### P0 — Two release blockers

| ID | Residual defect | Required remediation before unlock |
|---|---|---|
| **P0-01** | Fixed categorical character-transition shortcut and mixed registered-feature shortcuts retain systematic oracle signal. | Rework or formally narrow the numeric information contract, add cross-family sentinels, rerun every scientific check and recommit. |
| **P0-03** | Optional baseline provenance, incomplete validation, copied-prediction false passes and inconsistent archival/execution identity. | Mandate independently authenticated baseline implementation, configuration, prediction and study evidence. Repair execution identity and adversarially retest both profiles. |

### P1 — Seven mandatory corrections

| ID | Residual defect | Required remediation |
|---|---|---|
| **P1-03** | Nonfinite decision fields, unverified degeneracy and truthy activation flags. | Validate every applicable release field and independently derive allowable degeneracy. |
| **P1-04** | Missing alpha bypasses S2 flatness, contradictory context evidence passes. | Enforce complete state-specific contracts and independently reconcile coherence. |
| **P1-05** | Raw/summary endpoint disagreement, stale released-ATE coverage, malformed support masks. | Recompute containment from authoritative endpoints and bind typed masks to study dimensions. |
| **P1-06** | Standalone prefix input identity remains substitutable. | Independently authenticate both prescribed paired study inputs. |
| **P1-07** | Verification exception accounting can double-count scored jobs or exceed expected attempts. | Use exclusive job states and separate archive-level failure accounting. |
| **P1-08** | Uniform metadata omission and unbound transformed-study identity survive score-only adjudication. | Require complete canonical provenance and independently expected job identities. |
| **M1b-03** | Head-only interrupted recovery writes an internally invalid nonce history. | Make turnover recoverable through repeated interruption, completion and final verification. |

### P2 — One remaining precision item

| ID | Residual defect | Required remediation |
|---|---|---|
| **P2-03** | Stale whole-visit antisymmetry proof and inconsistent test/source descriptions. | Synchronize the mathematical explanation, helper terminology and threshold scope with the implemented design. |

---

## 11. Final independent disposition

The submitted artifact commitments, underlying population calculations, isolated six-lock symmetry proofs, smoothness repair, parser correctness and several custody hardening changes are verified.

The new scientific shortcut, promotion-eligible invalid baseline constructions and failed recovered-archive verification independently prevent approval.

A subsequent remediation pin must demonstrate:

1. Suppression or explicit scientifically justified treatment of the new categorical and mixed-feature shortcuts.
2. Mandatory dual-baseline provenance and correct execution/implementation identity reconciliation.
3. Complete release-state, interval, mask and transformed-study adjudication.
4. Conserved verification accounting through late failures.
5. Durable recovery that remains valid through repeated interruption and completed verification.
6. Recomputed commitments and independent regression evidence for each corrected defect.

No fitted scientific performance, candidate-estimator superiority, complete legacy regression pass or production sealed performance is certified by this audit.

**Final Gate 1c verdict — BLOCK.**

- **[R10_M1_LOCK] — WITHHELD**
- **[VETO/HOLD: R10_DEV_UNLOCK] — ACTIVE**
- **[VETO/HOLD: R10_SEALED_UNSEAL] — STRICTLY ACTIVE**

**Astra · Independent external scientific, statistical and cryptographic-custody auditor**