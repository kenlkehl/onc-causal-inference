# Astra — Round 9 Audit #1b
## Milestone 1b · Independent Adversarial Re-Audit of the DGP Suite and Mathematical Protocol

**Verdict: BLOCK — `[VETO: R9_DEV_UNLOCK]`**

| Audit attribute | Result |
|---|---|
| Baseline HEAD | `f6421215abbd3c6510b3519de9b94210a2b91da3` |
| Candidate generator SHA-256 | `7782868629c2d66f92c0e7439049b27828314f4440aa6b80e4eda12c609e2522` |
| Development manifest SHA-256 | `6427c55f2d56e42e28cfc98d2992187dcdf91b93db77ebf8e5d9825eb38b280b` |
| Sealed manifest SHA-256 | `a3c72f257a42e21451c6d4c7457a4d376833121224d066e8acf78dc29ef8a664` |
| Laws examined | 48 of 48 |
| Generated studies examined | 288 of 288 |
| Estimator fits performed by Astra | **0** |
| Repository files modified by Astra | **0** |
| Development unlock authorized | **NO** |
| Sealed execution authorized | **NO** |

This report contains aggregate diagnostics and source references only. Restricted sealed generator parameters and clinical content are withheld.

---

# 1. Executive summary

The remediation substantially improves the benchmark. The observable-chart oracles, factual treatment-reversal coupling, sharp-bound calculations, wide-panel geometry, three-state missing-text representation, and executable retired-suite rejection all survived substantial independent verification.

**The claim that all 30 prior findings have been remediated is false.** I found reproducible counterexamples to several mandatory pre-unlock guarantees.

| Critical finding | Independent result |
|---|---|
| Encounter chronology shortcut | A fixed 90-day count of encounters with unspecified availability predicts structural wall membership with **AUROC 0.741**, without reading clinical codes. |
| Numeric-note formatting | **12 of 35** discovered nonempty tokenizer digests exhibit value-dependent token counts. TinyOncBERT full-note length changes in **640 of 960** matched interventions. |
| Numeric semantic shortcut | Summing leading digits of recent four-digit quantities explains **48.65%** of oracle propensity variation on average, without interpreting any unit or clinical word. |
| All-local-tokenizer parity | The designated 27-tokenizer inventory passes the text checks. Eight additional local tokenizer digests exist, and one produces **12 per-word mismatches**. |
| Prior-round disjointness | Assertion-word intersections remain with R1, R2, R3, R4 and Power. One prior benchmark four-gram occurs in **118 rendered notes** through a sentence boundary. |
| Structural versus operational identification | The proposed positivity scan detects the actual walls, but also declares significant empty prefixes on **7/12 structurally identified ESS-collapse studies**. |
| Fold isolation | The proposed partition-demotion decision reads the full-context gate, allowing validation labels to affect fold-specific bound construction. |
| Confidence coverage | The empirical Manski clamp is removed. The replacement normal approximation can still have **16.55%** coverage in a permissible sparse-boundary example. |
| Sharpness scoring | A zero-width point placed anywhere inside each true sharp interval satisfies the proposed endpoint-error tolerance on **all four walls**. |
| Anti-cheating | All 24 sealed law-ID literals and tested case variants are rejected. Multiple sensitive oracle attributes and metadata accesses remain accepted. |
| Probe 6 | A noisy result improving on flat PEHE by only **10%** passes the executable strict adjudicator despite the protocol requiring 15%. |
| Source lock | Candidate hashes match the manifest, but the authoritative ledger still contains superseded hashes and the M1b artifacts remain untracked or modified. |

The internal clearance in `docs/swarm/round9/internal_audit_01b_dgp.md:17–21,29–42` does not withstand these additional checks.

## 1.1 Disposition totals

| Original severity | CLOSED | PARTIAL | OPEN | Total |
|---|---:|---:|---:|---:|
| P0 | 2 | 10 | 0 | 12 |
| P1 | 3 | 9 | 0 | 12 |
| P2 | 1 | 4 | 1 | 6 |
| **Total** | **6** | **23** | **1** | **30** |

`PARTIAL` means a substantive repair exists but at least one material requirement remains unsatisfied. Residual severity is assessed separately below. A historical P0 whose remaining defect is minor does not independently constitute a current P0.

## 1.2 Verification constraints

All independent Python verification used the requested interpreter, offline configuration, disabled bytecode generation, single-threaded numerical settings and disabled automatic pytest plugins. Hugging Face model/tokenizer loading used local files and disabled remote code.

I performed DGP sampling, direct enumeration, independent moment aggregation, frozen-encoder forward evaluation, non-fitting shortcut diagnostics, mathematical counterexamples and in-memory guard fixtures.

I did not execute the estimator-fitting portions of the test suite, including its fitted Ridge and logistic-regression probes. The independent semantic and BoW diagnostics below therefore have explicitly identified alternative statistics. I also did not execute a complete historical replay that would create output files.

## 1.3 Citation key

All line numbers refer to the inspected working-tree versions.

| Abbreviation | File |
|---|---|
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
| F | `oci/swarm_pipeline/followup_support.py` |
| N | `oci/swarm_pipeline/neural_numeric.py` |
| S | `oci/swarm_pipeline/schema.py` |

Baseline findings are from `docs/swarm/round9/astra_audit_01_dgp_protocol.md:89–874`.

---

# 2. Complete remediation disposition matrix

## 2.1 Prior P0 findings

| ID | Status | Independent verification evidence |
|---|---|---|
| **P0-01** | **PARTIAL** | D:902–915,1894–1922,2500–2522 · X:521–566 · M:84. No old deterministic hole detector successes. Minimum-magnitude AUROC 0.5016, variance 0.4946, skew 0.5005, normalized position 0.518. Zero decoded-bit errors. However, 10/40 active roles exceed the promised TV tolerance, maximum \(3.7749\times10^{-5}\). |
| **P0-02** | **PARTIAL** | D:2652–2657,2701–2749,2795–2800,2833–2871 · X:569–634. Signed-pair chronology AUROCs 0.5104 and 0.4995. Remaining wall-count AUROC 0.7559, other encounter-state availability AUROCs 0.8072 and 0.8030. Single-system pair-presence recovery is exact. |
| **P0-03** | **CLOSED** | D:2525–2539,2854–2869 · X:479–514. All 25,856 inspected RMST wall/control context notes have two sentences, including 6,303 missing states. Zero surface failures in 2,400 matched three-state triplets. The additional tokenizer mismatch does not involve the three-state concept. |
| **P0-04** | **PARTIAL** | D:675–769,1930–2023,2751–2774,2929–2974 · X:638–676 · M:81. All 54,400 active measurements have four digits and no active year ambiguity. All 72 template/unit cases parse. Value-dependent tokenizer signatures and strong leading-digit recovery remain. |
| **P0-05** | **PARTIAL** | X:52–56,68–126,296–338,423–466 · M:79. Designated 27 digests pass. Expanded inventory contains 35 nonempty digests, with 12 per-word failures on one additional tokenizer. The test pins only three hashes and checks only the first three fillers. |
| **P0-06** | **PARTIAL** | X:165–210,340–420 · P:19–26 · H:35,47–48 · T:371. Zero split-to-split polarity and codebook overlap, zero R5–R8 intersections. Earlier-round assertion intersections remain. One cross-sentence prior benchmark four-gram and two implementor-visible unit references require remediation. |
| **P0-07** | **CLOSED** | D:2243–2345,3091–3119,3281–3282,3349–3350,3444–3446 · X:767–771. Four sharp and schedule-sharp pairs reverse with zero error. Maximum discrete Manski reversal error \(2.84\times10^{-14}\). Zero factual outcome or event-indicator discrepancies. Three of four sharp intervals exclude zero. |
| **P0-08** | **PARTIAL** | T:264–275,316–322 · P:110,136. Random empirical clamping is removed. The corrected root bracket reproduces 1.95996398453996 at zero gap. Exact sparse-boundary coverage still falls as low as 0.165486 in the counterexample below. |
| **P0-09** | **PARTIAL** | T:238–263. One partition per outer training complement is specified. Full-context-dependent demotion, validation-selected gap replacement, possible zero-width collapse and unaccounted partition uncertainty remain. |
| **P0-10** | **PARTIAL** | T:191–203 · X:899–915 · E:324–506 · J:253–271. Reconstructed scan detects 12/12 walls and 60/60 training complements, with zero detections in 48 negative-control studies and 240 complements. Actual wall-axis counts reach 298. Threshold selection and the structural interpretation remain defective. |
| **P0-11** | **PARTIAL** | D:929–935,1030–1209,1673–1717,3472–3510 · X:846–898 · T:129–189. Structural and operational metadata are separated. All 12 traps have raw ESS below 10 and leave-largest-out ESS below 9. Five of 36 extreme severity-by-draw cells nevertheless contain zero rare-arm observations. The operational and structural gates conflict. |
| **P0-12** | **PARTIAL** | A:110–145,169–201,238–336 · L:56–96,443–471,982–1017 · X:1120–1199. All 96 tested sealed literal variants rejected. CLI and programmatic execution reject all tested unauthorized cases. Sensitive oracle attribute, metadata, reflection and mixed-case development-symbol gaps remain. |

## 2.2 Prior P1 findings

| ID | Status | Independent verification evidence |
|---|---|---|
| **P1-01** | **PARTIAL** | T:48–84 · U:852–874. Capping bias, inner-CV selection, training recentering and isotonic output protection are corrected. The effective-event proxy can exceed five with only one observed event. |
| **P1-02** | **CLOSED** | T:86–92 · U:7430–7445. Positive ridge curvature, constrained KKT interpretation, predictive calibration scope and the censoring-floor consistency limitation are stated correctly. Implementation-level floor sensitivity remains an M2 obligation. |
| **P1-03** | **PARTIAL** | T:100–121. The final sequence is specified, including exact flatness. Single-fold OOF evaluation still assesses a different rule from the final logit ensemble and global re-targeting. An elementary example gives 0.45 versus 0.40. |
| **P1-04** | **PARTIAL** | T:222–231. Correct unweighted joint-intercept DR-BLP recovers the original counterexample's marginal slope of 0.5. The conditional-unbiasedness wording, uncertainty claims and maximum grid-gap guarantee remain incorrect. |
| **P1-05** | **PARTIAL** | T:153–174 · D:2072–2114 · X:136–162,875–898. Exact moments checked over 277,344 permutations, maximum relative variance discrepancy \(2.24\times10^{-15}\). Both association tests reject in 12/12 dense traps and 0/12 matched RCTs under the reconstructed permutation procedure. Exchangeability, swap symmetry and IV separation remain unresolved. |
| **P1-06** | **PARTIAL** | D:1758–1824 · X:917–930 · T:205–209 · F:31–35,547–593. Relevant conditional terminal survivor counts are 6–14. Empirical censoring KM ranges from 0.07569 to 0.15527. Thresholds are now distinguished. The complete matched boundary and tie-control battery requested previously is absent. |
| **P1-07** | **CLOSED** | T:351–369 · E:482–515. The specification expressly disclaims complete collider erasure, preserves encounter-mode incompatibility, separates marginal/joint flags and specifies capped scaling plus shrinkage. This is specification closure, with dynamic implementation checks deferred. |
| **P1-08** | **PARTIAL** | T:380–390 · D:1570–1645,2803–2813. All six F4 laws are exact nulls with naive bias 6.208–24.041 EIF SE. The pure interaction has exactly zero measured marginal association. Five pools and PCs improve coverage but can still discard both interaction parents. |
| **P1-09** | **PARTIAL** | T:395–399 · D:2150–2182 · R:1875–1893. The BJ response is correctly designated a surrogate. The wide predictor perturbation distinguishes shared and censoring-only roles. The censoring-martingale formula mishandles event/withdrawal ties. |
| **P1-10** | **CLOSED** | T:402–407. Sequential screening and post-selection BH are explicitly framed as heuristic, with empirical validation required. No fitted recovery claim was independently certified. |
| **P1-11** | **PARTIAL** | P:58–75,85–119 · T:280–342 · S:450–474,499–545. Several formerly ambiguous metrics are pinned. Important denominator, target, missing-result and calibration exceptions remain. The revised endpoint tolerance permits zero-width success on all four walls. |
| **P1-12** | **PARTIAL** | P:47,80,125–126 · A:478–524,572–617,755–803,1081–1125. Eight individually failing probe fixtures all veto correctly. Query tolerance and negative affine activation pass. Noisy PEHE threshold, optional strict parameters and nonfinite handling remain defective. |

## 2.3 Prior P2 findings

| ID | Status | Independent verification evidence |
|---|---|---|
| **P2-01** | **PARTIAL** | T:155,162–168. Correct SVD complexity, centered spectral expression and strict-majority rule. The variance-degeneracy threshold still ignores target rescaling, and cancellation between variance components remains possible. |
| **P2-02** | **CLOSED** | D:860–899,2031–2055 · X:695–738. Independently generated complete panels covering 2,292 columns yield zero incorrect block degrees at absolute correlation threshold 0.22. Maximum active/noise mean and SD differences are 0.00617 and 0.00834. |
| **P2-03** | **PARTIAL** | D:2350–2352,2397–2486,3511–3525 · X:987–1035 · M:61,67,116. All 12 MC laws independently reaggregated with 250,000 fresh rows each. Maximum ATE discrepancy is 1.1263 combined MC SE. RMST Manski populated and misleading alias removed. Analytic symmetry, uncertainty labeling and test-budget requirements remain incomplete. |
| **P2-04** | **PARTIAL** | D:1649,1677–1681,1723–1727,1764–1765,2555–2563,2717 · M:129,134. Routine missingness is correctly documented in M. Several source guarantees remain overstated, including extreme-cell occupancy, ESS ratios and five-fold minimum wall sizes. |
| **P2-05** | **OPEN** | T:19 · P:127,136 · U:838–849,10975,12430–12435,12739–12757 · `tests/test_unified_v35.py:2099–2131`. Independently reproduced the 10/24 auxiliary membership discrepancy. Production fixture remains unchanged. Explicitly scheduled for M2. |
| **P2-06** | **PARTIAL** | H:21–23,44–63,115–125 · M:22–26 · P:124,135. Active hygiene scope is reconciled. Candidate digests verify. Ledger still records the superseded generator and manifest pair, and the M1b source snapshot is not cleanly tracked. |

## 2.4 Additional internal findings

| ID | Status | Independent result |
|---|---|---|
| **M1-A1 — TinyOncBERT transfer** | **PARTIAL** | Isolated frozen-embedding transfer has AUROC 1.0 for all 12 concept/split combinations, including local paraphrases. Full rendered matched pairs have zero inversions in 1,440 comparisons. One local-only full-note comparison falls below 0.90 under the independent no-fit score. X:423–466 evaluates isolated phrases only. |
| **M1-A2 — Numeric BoW memorization** | **PARTIAL** | The independent fixed TF-IDF similarity diagnostic is weak, with maximum squared correlation below 0.023. A different unit-blind leading-digit statistic remains highly predictive. The registered fitted Ridge statistic was not executed under this audit's no-fit restriction. |

---

# 3. Remaining and newly introduced findings

## P0 — Release blockers

### P0-R01 — Encounter decoys leave strong chronology and availability shortcuts

**References:** D:2542–2575,2652–2657,2701–2749,2795–2800,2833–2871,3041–3052,3070–3073 · M:83 · P:27

The revision successfully randomizes the order of the signed encounter pairs. It also improves the balance of RMST encounter counts.

However, multiple clinically blind representations still expose the intended latent state.

#### Structural positivity wall

Across the 2,848 query patients in the two positivity-wall laws, 867 belong to the unsupported region.

| Code-blind statistic | Query AUROC |
|---|---:|
| Total encounters in fixed preceding 30 days | 0.60189 |
| Total encounters in fixed preceding 60 days | 0.66820 |
| Total encounters in fixed preceding 90 days | **0.70493** |
| Encounters with unspecified availability in fixed preceding 90 days | **0.74096** |
| Recent encounters in the generating window | 0.70925 |
| Recent dual-system encounters with unspecified availability | **0.75590** |

The strongest diagnostic also produces a deterministic exclusion rule. Among 9,026 supported context patients, 2,422 can be excluded from wall membership without excluding a single unsupported patient.

D:2844–2850 balances the total number of special and decoy slots. It does not balance recent slots conditional on the true recent count.

#### Other encounter-state shortcuts

At D:2652–2657 and 2795–2800, the special encounter and its decoy differ in the distribution of `available_day`.

Counting encounters with unspecified availability inside a common specialty date range yields query AUROCs of **0.8072** and **0.8030** for the two affected encounter-state tasks.

#### F3 single-system recovery

Across 10,752 F3 context patients:

- Diagnosis-only and procedure-only representations each recover pair presence versus absence exactly.
- Among 7,764 nonzero pairs, individual-system chronology gives AUROC 0.51043 and 0.49946 for signed orientation.
- Opposite-system companion codes identify 453/698 and 427/650 rare-code carriers with zero false positives.

These last results distinguish the repaired signed-order problem from the remaining single-system recoverability. If single-system recognition is intended, the manifest must narrow its broader anti-shortcut claim.

**Required fix.** Generate the nuisance encounter schedule, system availability and lag pattern independently of the clinical state. Allocate active and decoy codes into compatible pre-existing slots. Match the joint recent/old count distribution and both system margins across every state. Add exhaustive setting-only, chronology-only, availability-only and single-system fixtures for all draws.

---

### P0-R02 — Numeric-note rendering still permits substantial shortcuts

**References:** D:675–769,1930–2023,2751–2774,2929–2974 · X:638–676 · M:81 · P:26,119 · N:148–199

The continuous measurement redesign fixes several genuine defects.

I confirmed:

- Four active measurements per sampled patient.
- 54,400 active measurements with exactly four digits.
- Zero active calendar-year collisions.
- All 72 isolated template/unit combinations parse correctly.
- All 36 paired conversion examples agree in canonical value.
- Zero active-template four-gram overlap between context and query.

The remaining failures are material.

#### A. Value-dependent tokenization

I varied a measurement across its supported range while holding its unit, template and surrounding words fixed.

Across the expanded tokenizer inventory, **594 of 2,520 tokenizer/template/unit combinations** produced more than one token count. Twelve distinct tokenizer digests failed.

A matched full-note TinyOncBERT intervention, changing one measurement at a time while holding all other note content fixed, yielded:

| Change in full-note token count over the value grid | Cases |
|---|---:|
| Constant | 320 |
| Varies by one token | 640 |
| **Total** | **960** |

For some tokenizer/measurement combinations, the isolated token-count category explains approximately **37.5%** of physical-value variation on the intervention grid.

The raw full-note TinyOncBERT length is much less predictive of the complete oracle. Its observed maximum squared correlation with propensity was approximately 0.0314. This distinction matters because small overall predictive correlation does not establish matched signatures.

#### B. A strong unit-blind leading-digit shortcut

The following statistic requires no trained model, clinical vocabulary, codebook, unit conversion or knowledge of template assignments.

1. Take the most recent note.
2. Find standalone four-digit measurements, allowing the displayed decimal conventions.
3. Sum their leading digits, including any qualifying distractors.

Across all 12 numeric-note draws:

| Oracle target | Mean squared Pearson correlation | Minimum |
|---|---:|---:|
| Propensity | **0.48654** | **0.39487** |
| Control-arm outcome mean | **0.46827** | **0.35706** |
| Treated-arm outcome mean | 0.09420 | 0.00014 |
| CATE | 0.14259 | 0.00013 |

This uses coarse numeric magnitude. It establishes that the benchmark's current numerical signal does not require the advertised SI conversion or longitudinal reasoning.

In particular, the development formatting allows a simple decimal-position normalization to recover canonical magnitudes without interpreting the unit.

#### C. Existing control does not implement its description

X:667–672 permutes the query propensity labels. It leaves the numeric input unchanged.

That establishes a random-label negative control. It does not test the implemented prediction pathway against randomized, syntax-preserving measurements.

My independent permutation of numeric values within identical unit-pattern groups produces weak mean associations, below 0.014 in the examined aggregate comparisons. Individual finite-sample realizations reach roughly 0.082.

Six distractor measurements are also accepted by the generic numeric parser. Their intended irrelevance must be demonstrated at the feature-selection level.

**Required fix.**

- Use paired renderings with overlapping displayed scales and independently randomized unit conventions.
- Construct a numerical mechanism where unit interpretation materially changes the answer.
- Add direct leading-digit, decimal-stripped, unit-blind and order-blind controls.
- Match per-tokenizer signatures or explicitly revise the impossible zero-signature claim before lock.
- Randomize actual rendered values, retaining the original evaluation targets.
- Include genuine syntactic ratio cases if P:26 continues to require them. The current longitudinal computed ratio does not exercise literal ratio parsing.

---

### P0-R03 — The all-local-tokenizer assertion remains false

**References:** X:52–56,68–126,296–338 · M:76–79 · P:25 · H:48

I recursively examined the relevant local Hugging Face, GRPO, model-storage, staged-model and TinyOncBERT locations.

The expanded search found 156 candidate file occurrences. After deduplication and exclusion of empty marker files, there were **35 nonempty tokenizer digests**.

The test's discovery logic reaches 27. It omits eight additional digests in earlier staged caches and nested model directories.

| Check | Result |
|---|---:|
| Designated inventory | 27 |
| Expanded nonempty digest inventory | 35 |
| Isolated text comparisons | 5,880 |
| Isolated total-count failures | 0 |
| Full rendered text comparisons, both orders | 117,600 |
| Full rendered total-count failures | 0 |
| Whitespace-isolated per-word vector failures | **12** |
| Three-state missing-text failures | 0 |

The additional failure occurs on tokenizer digest `0614fe83cada`, located under `/data1/vllm_cache/stage/v20/hub/`.

Its total sentence lengths agree, but its isolated per-word token-count vectors differ. This is the exact condition tested at X:323–330.

Inkling-2-Mini (`7f332727f9a3`) and Nemotron-3.5-Super-VL (`d0432ad8b1c2`) passed the independently expanded text checks.

One directory associated with a vocabulary digest initially failed automatic tokenizer construction. Another local configuration with the same vocabulary digest loaded successfully. This illustrates a further weakness in identifying tokenizer behavior solely through one vocabulary file.

**Required fix.** Publish an exact local inventory with loader type, relevant tokenizer configuration hashes and explicit duplicate/error handling. Fail on unexpected additions or removals. Expand discovery beyond the current staged version, repair the remaining per-word mismatch and test every filler in both orders.

---

### P0-R04 — Strict prior-round separation and secrecy are incomplete

**References:** X:165–210,340–420 · D:452,645,1577–1589 · P:19–26 · H:35,47 · T:371

The revised split-to-split codebooks and polarity vocabulary pass. I found zero diagnosis/procedure intersections even after normalization, and zero cross-split assertion-token intersections.

The prior-round test starts at R5. The governance requirement at H:47 includes R1–R8 and Power.

Using unambiguous polarity-token sets as defined in `benchmarks/swarm_bench_v1/assertion_lexical_controls.py:37–62`, I obtained:

| Prior suite | Minimum intersection across R9 sites | Maximum |
|---|---:|---:|
| R1 | 2 | 3 |
| R2 | 3 | 6 |
| Power | 2 | 5 |
| R3 | 2 | 2 |
| R4 | 1 | 2 |
| R5 | 0 | 0 |
| R6 | 0 | 0 |
| R7 | 0 | 0 |
| R8 | 0 | 0 |

Restricting the older inventories to binary polarity definitions also leaves nonzero intersections.

Relevant prior definitions are in:

- `benchmarks/swarm_bench_v1/adversarial_healthcare_dgps.py:108,312`
- `benchmarks/swarm_bench_v1/adversarial_healthcare_r2_dgps.py:103,441`
- `benchmarks/swarm_bench_v1/adversarial_healthcare_power_dgps.py:92,270`
- `benchmarks/swarm_bench_v1/adversarial_healthcare_unseen_text_dgps.py:96,289,482,675`
- `benchmarks/swarm_bench_v1/adversarial_healthcare_r4_dgps.py:123,271,419,567`

#### Four-gram boundary defect

The component-level four-gram comparison against all 28 earlier benchmark Python files gives zero intersections.

When complete notes are rendered, a four-gram crossing a concept/filler boundary matches `benchmarks/swarm_bench_v1/tier2b_locked.py:340`.

The relevant generator locations are D:452 and D:645. I counted **118 actual rendered notes** containing the overlap. The existing sentence-by-sentence test cannot detect it.

The R1–R8/Power component-level four-gram requirement otherwise passes my search.

#### Document secrecy

I found zero exact matches for the restricted seed components, clinical sentences, encounter settings, channel/codebook strings or sealed law identifiers in the four requested documents and the associated honesty guard log.

However, **P:26 and T:371 each contain a unit that is exclusive to the sealed numerical bank within Round 9**, presented as a generic conversion example. I am withholding the unit here.

The example is additionally problematic because a generic conversion between mass concentration and molar concentration requires analyte-specific molecular mass. N:156–176 treats these as distinct physical families.

The structural diversification has improved substantially, including follow-up timing, wall orientation and dense confounding. Some mechanisms still share the same underlying interaction graph across splits, including D:1577–1589.

**Required fix.** Extend the assertion inventory to all prior rounds, include actual rendered-note boundaries, remove the two restricted unit references, audit the implementor-visible documentation again, and reconcile the narrower P:20 requirement with H:47.

---

### P0-R05 — The positivity screen mistakes extreme positive overlap for structural nonidentification

**References:** T:129–142,176–203 · D:1673–1717,1719–1757 · X:846–915 · J:253–271

The non-circular eligibility reformulation is a genuine improvement.

I reconstructed the scan using context-only rich encounter vocabularies, recencies through the third occurrence, longitudinal latest/median values, manual axes, finite-presence indicators and deduplicated rank signatures. I used treatment-stratified five-fold assignments equivalent to U:838–849, including a fixed permutation.

| Diagnostic | Full context | Five-fold training complements |
|---|---:|---:|
| Positivity-wall eligible axes | 294–298 | 292–298 |
| Distinct finite-presence axes | 93–94 | 92–94 |
| Actual \(k_{\min}\) | 130 | 129–130 |
| True wall counts | 310–361 | 240–293 |
| Wall detections | **12/12** | **60/60** |
| Detections in four negative-control families | **0/48** | **0/240** |
| Detections in structurally supported ESS traps | **7/12** | **34/60** |

The last row is the principal defect.

The empty-prefix calculation rejects a practical overlap floor of 0.08. Rejection does not establish a population propensity of zero. The ESS-collapse laws have strictly positive treatment probabilities but can easily produce large empty empirical prefixes.

There is a related localization issue. Using the longest pure qualifying prefix exactly recovered the true unsupported set in only 4/12 full contexts and 19/60 training complements. The remainder sometimes included up to nine supported observations.

X:899–915 tests the known generating code and window and counts true wall members. It never exercises the proposed discovery procedure.

The current specification also leaves the following decisions open:

- Exact nonredundant axis set and canonical rank signature.
- Missing-axis endpoint handling.
- Selection among multiple qualifying prefixes.
- Quantitative definition of propensity corroboration.
- Arbitration between operational ESS failure and structural overlap failure.

J:269 currently assigns up to 0.05 to the joint family. T:194 proposes 0.025.

**Required fix.** Separate an empirical practical-overlap rejection from a structural-zero declaration. Specify conservative classification and precedence for simultaneous ESS and overlap evidence. Freeze the exact axis inventory, threshold selection, tie handling and joint-family allocation. Add fixtures covering all supported ESS laws as well as the explicit negative controls.

---

### P0-R06 — Fold-local partitions still depend on validation data, and the gap safeguard can collapse

**References:** T:238–263 · H:40 · D:2209–2281

Three separate issues remain.

#### A. Full-context demotion violates the asserted isolation

T:246–247 defines a fold-local rule learned only on the training complement.

T:248 subsequently requires a different partition if the full-context gate fired but the training-complement rule did not detect the wall.

Changing validation treatments, outcomes or censoring can therefore change the final partition used for that fold. The zero-leakage assertion at T:249 does not follow.

Aggregate ESS and support checks also cannot rule out an undetected unsupported subcell inside the nominally supported region.

#### B. The negative-gap fallback can return zero width

For an unsupported-region gap observation, consider:

\[
\widehat e_a=0.5,\qquad \widehat m_D=0.5,\qquad D_i=0.
\]

The AIPW gap contribution for an assigned observation is

\[
0.5+\frac{1}{0.5}(0-0.5)=-0.5.
\]

A validation sample containing predominantly assigned observations can produce a negative average gap.

T:257 then replaces that average with an IPW gap. If all observed validation gaps are zero, the replacement is exactly zero.

The crossover condition at T:263 checks a strict reversal, so equality escapes the safeguard.

Moreover,

\[
E\!\left[\frac{\mathbf1(A=a)D}{\widehat e_a}\mid X\right]
=
\frac{e_a}{\widehat e_a}E[D\mid X,A=a].
\]

Its asserted exact unbiasedness requires additional conditions on the estimated propensity. Selecting between AIPW and IPW using the validation average introduces further selection dependence.

#### C. The RMST assumption set differs from the sharp oracle's assumption set

T:240 permits arbitrary censoring dependence inside the unsupported region. D:2272–2280 identifies survival through the last supported boundary using the generating survival process.

I independently integrated the observable individual endpoint gap under the stated weaker unsupported-region assumptions. Across the two RMST walls, its width relative to the published sharp width ranges from **1.0000 to 1.2742**.

The proposed operational bound can therefore target a different identified set from the oracle used to score it.

**Required fix.** Make fold partitioning and demotion entirely training-only. Specify overlap assumptions in the RMST unsupported regime. Align oracle and estimator assumption sets. Use a prespecified conservative fallback for unstable or zero empirical gaps. Establish inference for the full selection procedure.

---

### P0-R07 — The replacement confidence interval has no demonstrated sparse-boundary validity

**References:** T:264–275,316–322 · P:110,136

The random empirical Manski projection has been removed correctly.

The corrected root bracket contains the zero-gap solution. Independent solution gives \(1.95996398453996\).

The population coverage claim remains too broad.

Consider the elementary binary law

\[
X\sim\operatorname{Bernoulli}(p),\quad A=X,\quad
Y(0)=0,\quad Y(1)=1-X.
\]

The upper population Manski endpoint and true ATE both equal \(1-p\). The observed upper endpoint equals \(1-\widehat p\).

With the document's `ddof=1` convention,

\[
\widehat s_U=
\sqrt{\frac{\widehat p(1-\widehat p)}{n-1}}.
\]

The coverage probability can be evaluated exactly by summing binomial probabilities.

| \(n\) | \(p\) | Exact upper-bound coverage |
|---:|---:|---:|
| 18 | 0.50 | 0.951874 |
| 19 | 0.50 | 0.916466 |
| 18 | 0.95 | **0.602786** |
| 18 | 0.99 | **0.165486** |

For example, at \(p=0.95\), the probability of observing exclusively treated patients is approximately 0.3972. The upper endpoint and its estimated standard error both equal zero on that outcome.

A wider numerical root bracket cannot repair a zero empirical standard error.

These are mathematical counterexamples to the general coverage guarantee. They do not establish that every sampled R9 law has poor coverage.

The document also alternates between confidence coverage for a scalar partially identified parameter and simultaneous coverage of the population identified set. Those are different requirements.

**Required fix.** Specify the inferential target and regularity conditions. Provide a conservative sparse-sample construction with demonstrated boundary validity, including zero-variance cases. Validate the full adaptive procedure under boundary sequences and multiple partitions. Correct the inconsistent standard-error denominator at T:275.

---

### P0-R08 — Anti-cheating registration is incomplete, and strict probe validation accepts prohibited outcomes

**References:** A:110–201,238–336,478–524,755–803,1081–1125 · D:3492–3559 · X:1120–1199 · P:22,125–126

#### Static perimeter

I supplied synthetic Python source through an in-memory source reader and invoked the real AST scanner.

| Fixture | Result |
|---|---:|
| 24 sealed law IDs × four case variants | 96/96 rejected |
| 24 development law IDs × four case variants | 96/96 rejected |
| Representative generated metadata vocabulary | 12/34 rejected |
| Existing pipeline files | 27 checked, zero reported violations |

The remaining accepted access patterns include sensitive query outcome and propensity attributes, population ATE, concept labels, both unsupported-mask aliases, private numerical-law helpers and reflective access to private registry attributes.

The development prefix is treated inconsistently between direct identifiers and string literals at A:238–244,323–326. A mixed-case development symbol and the bare development-tier string pass.

Some metadata names legitimately overlap proposed estimator output keys. A blanket string prohibition would create false positives. The scanner needs to distinguish oracle reads from authorized prediction-output construction.

#### Probe 6 threshold mismatch

P:126 requires both clean and noisy PEHE to improve over flat PEHE by at least 15%.

A:764–765 uses 0.85 for clean and **0.95 for noisy**.

I supplied five synthetic probe-result pairs with:

\[
\mathrm{PEHE}_{clean}=0.80\,\mathrm{PEHE}_{flat},
\qquad
\mathrm{PEHE}_{noisy}=0.90\,\mathrm{PEHE}_{flat}.
\]

The degradation ratio is 1.125. The actual `run_r9_strict_invariance_probes` returns **PASS**.

This fixture violates P:126.

The supposedly mandatory entrypoint additionally permits Probe 6 to be disabled, the five seeds to be replaced by one seed, and the median threshold to be relaxed.

#### Nonfinite affine-probe failure

A:491,514 initializes the worst discrepancy at zero and updates it using `max`.

With synthetic all-NaN withheld predictions, the affine probe returns **PASS**. Python's comparison behavior leaves the existing zero as the maximum when the subsequent argument is NaN.

S:450–473 explicitly allows all-NaN point predictions for valid withholding, so upstream schema validation does not eliminate this case.

**Required fix.**

- Expand AST fixtures to every sensitive oracle field, access form and case variant.
- Require finite componentwise probe discrepancies before aggregation.
- Enforce the 0.85 noisy threshold.
- Require the exact five distinct registered seeds and a non-configurable production threshold.
- Separate exploratory probe configuration from the authoritative release decision.

---

### P0-R09 — Gate 4 can award sharpness to a collapsed point

**References:** P:110–112 · T:263–265,316–330 · S:499–545

The endpoint criterion is

\[
|\widehat L-L^*|+|\widehat U-U^*|
\le 0.35W_M,
\]

where \(W_M\) is the population Manski width.

For any point \(c\in[L^*,U^*]\), report the degenerate interval \([c,c]\). Then

\[
|c-L^*|+|c-U^*|=U^*-L^*=W_*.
\]

My independent enumeration yields

\[
0.0766485\le W_*/W_M\le0.3254251
\]

across all four structural walls.

Consequently, the collapsed interval satisfies the endpoint criterion on **every wall**. It also satisfies both upper-width requirements automatically.

The separate CI coverage condition permits a broad confidence interval around an artificially narrow plug-in estimate. The schema checks ordering and finiteness, but does not require recovery of the identified set.

The revised oracle intervals excluding zero do not remove this loophole.

**Required fix.** Require separate lower and upper endpoint accuracy relative to the oracle sharp width, explicit nondegeneracy when structural uncertainty is positive, and an identified-set coverage diagnostic. Define the relationship between the plug-in interval and its confidence interval. Include an adversarial zero-width fixture in the executable adjudicator.

---

## P1 — Major remaining issues

### P1-R01 — ESS collapse is real, but the extreme-cell guarantee is overstated

**References:** D:1673–1717 · X:846–873 · T:176–189 · M:134–135

| Diagnostic | Independent result |
|---|---:|
| Raw minimum-arm Kish ESS | 3.772–9.870 |
| Leave-largest-out minimum ESS | 3.048–8.908 |
| Draws with both below 10 | 12/12 |
| Pooled rare-arm extreme observations | 2–9 |
| Empty extreme severity-by-draw cells | **5/36** |
| Empty extreme complete-stratum-by-draw cells | **90/144** |
| Maximum raw ESS ratio | 0.06951 |
| Draws violating source claim of ratio below 0.06 | 2/12 |
| Minimum supported-overlap control ESS | 169.26 |
| Minimum supported-overlap control ESS ratio | 0.3891 |

X:859–863 verifies pooled occupancy and weaker numerical thresholds. It cannot establish nonempty individual extreme cells.

The unconditional sampling design also has a positive probability of drawing zero pooled extreme observations, approximately 0.28–0.29% per draw for the inspected structural distributions.

Threshold reachability has improved. Capping oracle inverse weights at 50 yields minima between approximately 10.97 and 15.44, illustrating the importance of the newly proposed pre-clipping diagnostic.

The actual learned-propensity gate remains unverified under the no-fit constraint.

**Required fix.** Define precisely whether occupancy refers to the pooled tail, severity levels or complete strata. Test the claimed version and align the documentation. Retain leave-largest-out checks and specify operational precedence over practical-overlap alarms.

---

### P1-R02 — Study dimensions provide a benchmark-family shortcut

**References:** D:954–967,1030–1209 · H:36–38 · P:42

Grouping the 48 laws solely by observed context size, outcome type and modality produces 27 groups.

- Seventeen groups contain a single law.
- Forty of 48 laws belong to groups with a unique ATE feasibility label.
- Six infeasible laws have their feasibility determined uniquely by these dimensions.

The dense confounding/RCT pair and positivity pair improve this design. Other trap/control pairs retain different study dimensions, including the supported-overlap, RMST follow-up and heterogeneity power comparisons.

A candidate must not exploit such design-specific sizes. Nevertheless, the benchmark should also resist accidental recovery through these observable properties.

**Required fix.** Match sample sizes across mechanism/control pairs where sample size is not the causal distinction. Include repeated geometry across feasibility categories and a blinded dimension-only diagnostic. Add the missing strong-IV and matched small-sample boundary fixtures.

---

### P1-R03 — Stage-A effective-event eligibility can certify a one-event dataset

**References:** T:48–84 · U:852–874

The new definition is

\[
k_{\mathrm{eff}}=\mathrm{ESS}\min(\bar Y_w,1-\bar Y_w).
\]

Consider 100 negative observations weighted one and one positive observation weighted ten.

Then

\[
\mathrm{ESS}=\frac{110^2}{100+100}=60.5,
\qquad
k_{\mathrm{eff}}=60.5\frac{10}{110}=5.5.
\]

Both eligibility thresholds at T:65 pass, despite a single observed positive event.

The outcome-specific event ESS is exactly one.

The affine argument also needs a constant-training-outcome exception. U:861–862 returns fixed scale 1.0 in this case, which does not transform with \(|c|\) for arbitrary prediction inputs.

**Required fix.** Require separate weighted event and nonevent ESS, with minimum raw counts. Define the constant-outcome fallback explicitly and test degenerate calibration inputs.

---

### P1-R04 — Stage-B validation still scores a different prediction function

**References:** T:100–121

The scalar monotone root and constant-contrast fallback are now specified clearly.

The final query prediction, however, averages fold predictions on the logit scale. The context reference is formed from a single held-out prediction per patient.

For two fold predictions of 0.1 and 0.8:

\[
\frac{0.1+0.8}{2}=0.45,
\]

while

\[
\sigma\!\left(
\frac{\operatorname{logit}(0.1)+\operatorname{logit}(0.8)}2
\right)=0.40.
\]

If the target context moment is 0.45, the context-reference intercept correction can be zero even though the query ensemble has expectation 0.40 under identical covariate distributions.

Holding the other arm fixed transfers that discrepancy directly into the CATE.

The gap can persist with arbitrarily many repeated context and query observations. Sampling variability alone does not explain it.

**Required fix.** Validate an honest ensemble-equivalent deployed rule using an additional outer layer or establish sufficient stability conditions and quantify the discrepancy. Make the final context/query coherence gate account for the actual deployed transformation.

---

### P1-R05 — DR-BLP and grid guarantees remain overstated

**References:** T:222–231

The unweighted projection with a joint intercept correctly fixes the original heterogeneous-propensity slope error.

Three qualifications remain.

1. The conditional expectation of a cross-fitted DR pseudo-outcome equals the true conditional contrast under appropriate nuisance-model conditions. Cross-fitting alone does not make that identity exact.
2. HC3 applied to learned OOF predictors does not automatically account for shared training observations, nuisance fitting and selection of the contrast direction.
3. The first adjacent grid points are 0.10 and 0.16. For an optimal scale of 0.13, each differs by approximately **23.08%** relative to that optimum.

A maximum ratio of 1.6 is insufficient to guarantee the advertised ±20% multiplicative coverage. A sufficient adjacent-ratio bound for that interpretation is 1.5.

**Required fix.** Correct the propensity/nuisance assumptions, distinguish descriptive HC3 uncertainty from valid post-selection inference, and tighten the grid or weaken the stated approximation guarantee.

---

### P1-R06 — The global association procedure is not a calibrated confounding test

**References:** T:153–174 · X:136–162,875–898 · D:2072–2114

The Kazi–Aoual mean and variance formulas pass independent exhaustive enumeration.

| Verification | Result |
|---|---:|
| Small-sample configurations | 30 |
| Exhaustively evaluated permutations | 277,344 |
| Maximum relative variance error | \(2.24\times10^{-15}\) |
| Dense raw treatment \(z\) | 3.159–8.617 |
| Dense ridge treatment \(z\) | 3.020–5.236 |
| Dense raw outcome \(z\) | 5.720–9.198 |
| Dense minimum effective rank/minority size | 0.845 |
| Joint association rejection, dense | 12/12 |
| Joint association rejection, matched RCT | 0/12 |
| Stronger treatment-only permutation threshold, dense | 11/12 |

The permutation calculation used an independent deterministic numerical stream, 2,000 permutations, standardized zero-imputed panels and both registered kernels. It does not evaluate the remaining fitted OOF conditions.

Several theoretical defects remain:

- Seeding from \((n,n_1)\) changes the permutation stream under treatment reversal whenever \(n_1\ne n_0\).
- Globally permuting arm-centered outcomes requires residual exchangeability across arms. Different arm variances and distributions violate that condition.
- Separate treatment and outcome associations can arise from disjoint instrument and prognostic feature blocks with no confounding.
- The selective Gaussian/permutation tail rule does not have a supplied calibration argument.
- The variance guard compares against a threshold independent of target scale even though the variance scales as \(c^4\) under \(v\mapsto cv\).

The claim of zero high-dimensional RCT/IV false abstention remains unsupported generally.

**Required fix.** Use a swap-invariant permutation stream, an exchangeability-valid outcome procedure, and calibrated tail logic. Test disjoint instrument/prognostic blocks and heterogeneous outcome scales. Make all numerical thresholds dimensionally consistent.

---

### P1-R07 — The RMST censoring residual mishandles ties

**References:** T:395–399 · R:1875–1893 · D:2150–2182

The wide RMST redesign correctly includes predictors affecting both event and censoring mechanisms, alongside a censoring-only distractor. Direct covariate perturbations confirm these distinct roles.

The screening-surrogate disclosure is also appropriate.

However, the residual at T:398 subtracts the censoring cumulative hazard evaluated at each observed time under an events-before-censoring convention.

Consider three patients at time \(t\):

- One experiences the event at \(t\).
- One withdraws at \(t\).
- One remains at risk beyond \(t\).

After event removal, the censoring risk set contains two patients. The censoring hazard jump is \(1/2\).

The event patient should not receive that same-time censoring compensator. Subtracting the jump from all three produces a residual sum of \(1-3/2=-1/2\). Recentring hides the aggregate discrepancy without restoring the individual risk-set calculation.

**Required fix.** Apply the predictable risk-set compensator under the chosen ordering. Add tied event/withdrawal, administrative completion, post-horizon and zero-censoring fixtures. Extend the sparse RMST negative controls across these cases.

---

### P1-R08 — Five-pool PC compression does not guarantee interaction recovery

**References:** T:380–390 · D:1570–1645,2803–2813

The enhanced F4 construction is substantially stronger. Independent census enumeration verified exact zero treatment effects in all six laws, zero relevant binary interaction-parent marginals, and large allocation bias.

The five-pool representation resolves the previous grouping problem.

Nevertheless, top-five principal components and top-five treatment-marginal coordinates can both omit a low-variance pure interaction. Standardizing the individual columns does not eliminate low-eigenvalue contrast directions inside correlated blocks.

Repeated eigenvalues additionally make principal-component selection at a truncation boundary nonunique. Canonical signs alone do not resolve rotations within a tied eigenspace.

The RMST remainder at T:380 contains an unspecified weight function and lacks sufficient definitions to constitute an independently checkable derivation.

**Required fix.** Add a permutation-equivariant interaction-search route that can retain low-variance contrasts, define eigenspace tie handling, test an explicit adversarial fixture, and supply the actual survival/censoring remainder for the chosen estimating equation.

---

### P1-R09 — The scoring contract remains nonunique

**References:** P:58–75,85–119 · T:280–342 · S:450–545

I audited all 12 ambiguities identified in Audit #1.

| Scoring issue | Disposition | Remaining requirement |
|---|---|---|
| Overall aggregation | PARTIAL | Equal arm, draw and law weights are defined. Pin normalization before aggregation and aggregation of relative improvement. |
| ATE target | PARTIAL | P:61 reserves `ate_query` for query coherence, while P:100 compares the predicted query mean to released population ATE. Reconcile these definitions. |
| Brier definition | CLOSED | P:69 correctly distinguishes excess oracle Brier from expected realized Brier. |
| Baseline abstention | PARTIAL | P:67 requests two summaries but does not choose which controls promotion or define a zero-paired-result outcome. |
| Constant comparator | CLOSED | P:62 uses the candidate's released ATE. |
| Near-zero denominator | PARTIAL | P:63 uses an outcome-SD floor even for differently dimensioned metrics, including squared error and normalized errors. |
| Clean controls | CLOSED | P:64–65 gives a machine-readable inclusion rule. |
| CATE null denominator | CLOSED | P:66 includes the required null and underpowered controls. |
| Calibration intercept | PARTIAL | Intercepts are distinguished. Regularization, undefined low-variance cases and solver failure still need executable conventions. |
| Heteroskedastic quartiles | PARTIAL | The tail inequalities are specified. Pooling order, quantile interpolation, empty tied groups and slope degeneracy remain open. |
| Realized query ECE | CLOSED | P:70 replaces the unavailable realized outcome with a uniquely defined fractional-mass oracle ECE. |
| Invalid predictions | PARTIAL | Candidate nonfinite releases fail. Baseline invalidity, uncomputed gates, solver nonconvergence and unvalidated new fields still lack complete treatment. |

#### Additional scoring defects

**Binary calibration ridge perturbation.** P:71 claims the penalty changes interior slopes by less than \(10^{-5}\).

For equal masses at working logits \(\pm0.1\) with oracle probabilities \(\sigma(2\eta)\), the penalized slope solves

\[
0.1\{\sigma(0.1\beta)-\sigma(0.2)\}
+2\times10^{-6}(\beta-1)=0.
\]

The solution is approximately **1.99919263**, differing from 2 by \(8.07\times10^{-4}\).

**CATE opening.** P:74 and P:93 need one exact definition of an opened draw, treatment of laws with no defined slopes, and weighting of the conditional slope. Otherwise conditional averaging can omit difficult laws.

**Localization.** P:112 adds valuable within-wall specificity. T:280–342 does not define a corresponding mandatory row-level structural-support prediction field with agreed arm aggregation.

**New interval fields.** S:524–545 validates existing Manski and legacy endpoints. It does not validate all the new CI and stratified interval fields, their ordering, or mutually consistent duplicated representations.

**Null and numeric comparisons.** P:94 does not define the exact comparator for zero ATE degradation. P:119 does not specify the comparison statistic, denominator, randomization repetitions or failure behavior for the two numerical ablations.

**Required fix.** Complete the executable metric specification before development evaluation. Include hand-calculated fixtures for every exception above and the degenerate-bound attack in P0-R09.

---

### P1-R10 — The shared launcher protects execution but its merger and future authorization remain incomplete

**References:** L:56–96,443–471,583–618,885–921,945–1017

The execution path is materially improved and currently fails closed. I independently checked the retired, unauthorized, unknown and mismatched calls documented in Section 4.

Two adjacent issues remain.

1. The merger checks particular restricted suites and retired names, but does not apply a positive authorization rule to every purportedly active suite. An unknown historical suite can retain an `ACTIVE` label through the inspected status logic.
2. The programmatic execution API captures provenance without enforcing the same clean-head authorization checks as the CLI. The current empty active registry prevents actual execution. This becomes relevant when a suite is activated.

The CLI's merge branch also does not forward the parsed retired-regression-only option to the read-only merger.

**Required fix.** Separate immutable historical replay authorization from fresh execution authorization. Require positive registry and manifest identity checks when assigning blind status. Apply clean-source and authorization requirements inside the execution API itself.

---

## P2 — Minor defects and verification debt

### P2-R01 — Small-manual marginal equivalence exceeds its stated tolerance

**References:** D:1894–1922,2500–2522 · M:84

Across 204 non-tiny discrete studies, the revised small-manual construction behaves substantially better.

| Diagnostic | AUROC |
|---|---:|
| Minimum absolute magnitude | 0.5016 |
| Variance | 0.4946 |
| Skewness | 0.5005 |
| Normalized column position | 0.5180 |
| Missingness | 0.5000 |
| Selected empirical quantiles | 0.4928–0.5150 |

The original minimum-magnitude cutoff identifies zero of the 228 active and 2,492 inactive column instances.

Nevertheless, D:1919 uses

\[
c_{\rm grid}=\operatorname{round}(c_0,4)+0.00005.
\]

This consistently selects an upward-shifted midpoint. The exact discrepancy between the desired positive-bit mass and the background upper-tail mass is

\[
\left|p_1-\frac{F_{\rm hi}-F(c_{\rm grid})}{F_{\rm hi}-F_{\rm lo}}\right|.
\]

Ten of 40 active roles exceed \(2\times10^{-5}\), attaining \(3.7749349\times10^{-5}\).

I found no practically useful marginal active-column detector from these features.

**Required fix.** Use the nearest admissible midpoint or a finer grid. Test the actual analytic TV discrepancy and qualify claims of exact equality after rounding.

---

### P2-R02 — MC uncertainty and analytic symmetry remain incompletely represented

**References:** D:2116–2133,2350–2352,2397–2486 · X:987–1035 · M:61,67,116

The source now records the ATE MC standard error and supplies bounded-outcome Manski references for the wide laws.

Remaining issues:

- X:1005 uses 50,000 independent rows despite P:28 requiring at least 250,000.
- X:989–998 omits the dense and matched high-dimensional RCT families.
- X:1008–1009 evaluates unrounded numeric values.
- M:61 describes MC-estimated Manski endpoints as exact.
- The development continuous wide law has analytical ATE 1.1 under its symmetric independent block construction, while M:116 reports the MC approximation 1.1089.

The independent MC results support overall numerical accuracy. They do not justify replacing available exact population quantities with frozen simulation noise.

**Required fix.** Use analytic symmetry whenever available, publish relevant MC uncertainty for other population moments and endpoints, and align the independent test budget with P:28.

---

### P2-R03 — Residual generator comments and tests overstate guarantees

**References:** D:1649,1677–1681,1723–1727,1764–1765,2555–2563 · X:846–933 · M:129,134

The corrected routine-visit probabilities are

\[
P(\text{system absent})=0.4475,
\qquad
P(\text{both absent})=0.254125.
\]

Across 150,533 mixed F3 visits, 24,549 were uncoded. The mixed-visit frequency need not equal the background-only probability.

Observed tiny-law minority-arm sizes ranged from four to nine.

The registered production-style five-fold reconstruction also yields development wall counts below the minimum stated at M:134.

**Required fix.** Distinguish population calculations, realized frozen-draw extrema, unconditional statements and test acceptance thresholds throughout D, X and M.

---

### P2-R04 — A general schedule-sharp helper has an unexercised boundary defect

**References:** D:2243–2266

The current four structural walls pass the sharp-bound tests.

The general RMST helper nevertheless assigns a schedule-specific lower endpoint of zero when an arm is entirely missing.

If the known discrete event schedule precludes events before its first assessment, the schedule-restricted lower endpoint should equal the earliest permissible failure time.

**Required fix.** Separate the unrestricted and schedule-specific missing-arm lower endpoints and add a hypothetical missing-arm RMST fixture.

---

### P2-R05 — Stage 6 isolation fixture remains outstanding

**References:** T:19 · P:127,136 · U:838–849,10975,12430–12435,12739–12757 · `tests/test_unified_v35.py:2099–2131`

I independently reconstructed the two treatment-stratified auxiliary partitions.

The outer training complement has 50 rows. The relevant inner-training subset has 24 rows, of which **10 change fold assignment** between the historical test assumption and production partition.

The documentation acknowledges the issue. The fixture itself remains unchanged.

**Required fix.** Follow the registered M2 plan. Use the production partition helper and retain every held-out prediction and fitted-weight isolation assertion.

---

### P2-R06 — The lock ledger remains unsynchronized

**References:** H:21–23,44–63,71–79,115–125 · M:22–26 · P:124,135

The current source and generated manifest values match M:22–26. Neither candidate manifest digest is recorded in the authoritative lock table at H:60–61.

The following M1b artifacts remain modified or untracked:

- Generator.
- DGP tests.
- Anti-cheating module.
- Shared sealed launcher.
- Round 9 documentation directory.

H:125 also refers to historical counts of 22 sealed identifiers and 26 tokenizers. The current suite contains 24 sealed laws, and the expanded tokenizer inventory contains 35 nonempty digests.

H:44 prohibits staging untracked Astra audit files while P:135 requires the approved audit artifact in the tracked lock. Distinguish approved audit deliverables from unrelated scratch material.

#### Retired generator and manifest integrity

All nine retired generator source digests match the ledger.

Seven current manifest recomputations match directly. The other two require the historical schema dependency versions.

| Retired suite | Locked manifest prefix | Current recomputation prefix |
|---|---|---|
| R6 | `cecda21df953` | `86d12c64bf01` |
| R7 | `6f4d18da4de3` | `3ca66a5d3e7b` |

The relevant manifest dependency code is in:

- `benchmarks/swarm_bench_v1/adversarial_healthcare_r6_dgps.py:527–554`
- `benchmarks/swarm_bench_v1/adversarial_healthcare_r7_dgps.py:1165–1192`

I substituted the historical hashes of the two schema dependencies in memory using their pre-change Git versions. Both locked manifest digests were recovered exactly.

This is evidence of pre-existing dependency drift. I found no Round 9 modification of a retired generator.

**Required fix.** Record the immutable historical schema dependency versions alongside the retired manifests. Synchronize the candidate ledger only after remediation, independent verification and a clean tracked commit.

---

# 4. Independent verification matrix

## 4.1 Suite-wide oracle and factual-data verification

| Check | Scope | Independent result | Disposition |
|---|---:|---|---|
| Study generation | 288 studies | 288 unique study IDs | PASS |
| Generated context rows | 236,128 | Structural and factual checks completed | PASS |
| Generated query rows | 68,352 | Arm and contrast consistency checked | PASS |
| Structural identification labels | 288 | 264 structurally point-identified | PASS |
| Operational ATE labels | 288 | 228 feasible, 60 infeasible | PASS |
| Powered CATE denominator | 288 | 132 powered studies | PASS |
| Feasible null/underpowered denominator | 288 | 96 studies | PASS |
| Clean controls | 288 | 84 studies | PASS |
| Structural wall studies | 24 | Correct oracle categories | PASS |
| Discrete census enumeration | 36 laws, 2,164 cells | Independent moment aggregation | PASS |
| RMST census enumeration | 368 cells | Independent failure/censoring probability integration | PASS |
| F2 shifted query rows | 687 | Zero mask, mean or propensity discrepancies | PASS |
| Factual treatment reversal | 236,128 outcomes | Zero discrepancies | PASS |
| RMST event reversal | 73,624 indicators | Zero discrepancies | PASS |
| Sharp-bound reversal | Four walls | Maximum error exactly zero | PASS |
| Schedule-sharp reversal | Four walls | Maximum error exactly zero | PASS |
| Manski reversal | 27 bounded discrete laws | Maximum error \(2.84\times10^{-14}\) | PASS |
| Sharp intervals excluding zero | Four walls | Three of four, consistent with the qualified claim | PASS |

**References:** D:1274–1338,1452–1532,2193–2394,3091–3155,3184–3558.

### Independent discrete-oracle discrepancies

The following maxima compare independently recomputed moments against generator references using the structural conditional probability tables.

| Quantity | Maximum absolute discrepancy |
|---|---:|
| ATE | \(2.49\times10^{-14}\) |
| CATE SD | \(1.27\times10^{-14}\) |
| Fair-randomization outcome SD | \(7.11\times10^{-14}\) |
| Finite EIF SE | \(8.88\times10^{-16}\) |
| Overlap factor | \(3.33\times10^{-16}\) |
| Robinson oracle diagnostic | \(3.55\times10^{-15}\) |
| Population Manski endpoints | \(8.53\times10^{-14}\) |
| RMST conditional mean | \(8.53\times10^{-14}\) |
| RMST conditional variance, raw squared-day scale | \(1.27\times10^{-11}\) |

The squared-day discrepancy is consistent with floating-point evaluation of equivalent moment formulas. The same issue arises in the independent shifted-query second-moment calculation, with a maximum raw discrepancy of approximately \(1.64\times10^{-11}\).

The literal absolute \(10^{-12}\) criterion in P:28 should specify units or use a normalized tolerance for squared quantities.

All four structurally unsupported discrete laws have infinite oracle EIF variance. The remaining 32 discrete laws have finite variance.

### Independent MC verification

I generated new distributions for all 12 continuous-observable reference laws, with **250,000 independent rows per law**, totaling three million rows. Complete wide panels were generated in batches, including inactive blocks and missingness. Numeric measurements were rounded to their displayed canonical resolutions.

The structural conditional-response functions were reused. Sampling, moment aggregation, variance calculations, RMST probability integration and reference comparisons were independently implemented.

| Quantity | Maximum discrepancy |
|---|---:|
| ATE divided by outcome SD | 0.002221 |
| ATE divided by combined MC SE | 1.1263 |
| CATE SD divided by outcome SD | 0.00225 |
| Relative outcome-scale error | 0.00281 |
| Relative EIF SE error | 0.00148 |
| Horizon-normalized Manski endpoint error | 0.000311 |

These results support the accuracy of the reference generator. They do not close the documentation and analytic-symmetry issues in P2-R02.

## 4.2 Shortcut and representation verification

| Audit | Evidence | Result |
|---|---|---|
| Small-manual deterministic hole | Zero successes across 2,720 non-tiny discrete column instances | PASS |
| Small-manual distribution guarantee | 10/40 TV violations | FAIL |
| Manual metadata and decoding | Zero observed bit discrepancies | PASS |
| Wide correlation geometry | 2,292 columns, zero degree discrepancies | PASS |
| Signed F3 pair chronology | AUROC 0.5104 / 0.4995 | PASS |
| F3 single-system presence | Exact recovery | FAIL |
| Positivity chronology | Fixed-window AUROC 0.7049 | FAIL |
| Positivity availability | Fixed-window AUROC 0.7410 | FAIL |
| Other encounter-state availability | AUROC 0.8072 / 0.8030 | FAIL |
| RMST encounter nuisance counts | Context AUROCs approximately 0.498–0.507 | PASS |
| RMST query availability/chronology | AUROC approximately 0.5056 | PASS |
| Three-state missing text | 2,400 matched interventions, zero surface mismatches | PASS |
| Designated 27 tokenizer digests | No isolated, per-word or full-note text mismatches | PASS |
| Expanded 35 tokenizer digests | Twelve isolated per-word mismatches | FAIL |
| TinyOncBERT isolated transfer | All 12 overall/local comparisons AUROC 1.0 | PASS |
| TinyOncBERT full-note transfer | Minimum overall 0.90167, minimum local 0.891875, zero matched inversions | PARTIAL |
| Numeric active digit widths | 54,400/54,400 correct | PASS |
| Numeric template SI parsing | 72/72 isolated cases | PASS |
| Numeric year ambiguity | Zero active year collisions | PASS |
| Numeric token-count parity | 594/2,520 variable signatures | FAIL |
| Recent leading-digit statistic | Propensity mean squared correlation 0.48654 | FAIL |
| Independent TF-IDF similarity | Maximum squared correlation below 0.023 | PASS for diagnostic |
| Width-preserving digit-blind similarity | Maximum squared correlation below 0.020 | PASS for diagnostic |
| Within-unit value randomization | Mean squared correlations below 0.014 | PASS for diagnostic |
| Registered fitted Ridge/linear probes | Excluded by no-fit rule | UNVERIFIED |

The no-fit TinyOncBERT diagnostic uses normalized mean-pooled frozen embeddings and an average context positive-minus-negative direction. The TF-IDF diagnostic uses a fixed cosine-similarity matrix applied to centered context oracle quantities. Neither result is represented as a fitted estimator result.

## 4.3 Feasibility and mathematical verification

| Audit | Independent result | Disposition |
|---|---|---|
| Structural/operational metadata separation | 264 versus 228 studies | PASS |
| Raw ESS collapse | 12/12 below 10 | PASS |
| Leave-largest-out ESS collapse | 12/12 below 9 | PASS |
| Individual extreme severity occupancy | 5/36 cells empty | FAIL |
| Supported-overlap control | Minimum ESS 169.26 | PASS |
| Dense block coherence | All dense draws satisfy reconstructed association diagnostics | PASS |
| Matched RCT association | Zero joint permutation detections | PASS |
| Kazi–Aoual moments | 277,344 exhaustive permutation evaluations | PASS |
| Full-context wall detection | 12/12 | PASS |
| Training-complement wall detection | 60/60 | PASS |
| Explicit negative-control false detections | 0/48 full, 0/240 complements | PASS |
| ESS traps falsely suggesting structural wall | 7/12 full, 34/60 complements | FAIL |
| Sparse RMST conditional horizon survivors | 6–14 | PASS |
| Projection-free CI formula | Corrected numerical bracket | PASS |
| Sparse-boundary confidence coverage | Exact counterexample 0.165486 | FAIL |
| Fold-specific partition isolation | Full-context decision dependency remains | FAIL |
| No-zero-width guarantee | Explicit zero-IPW-gap counterexample | FAIL |
| Marginal DR-BLP estimand | Original sign-reversal error corrected | PASS |
| Multiplicative grid coverage | 23.08% uncovered relative discrepancy | FAIL |
| Identified-set sharpness scoring | Degenerate interval passes all four walls | FAIL |

## 4.4 Anti-cheating, invariance, secrecy and source verification

| Audit | Independent result | Disposition |
|---|---|---|
| Existing pipeline AST | 27 files, zero violations | PASS |
| Active/new `np.empty(` | Zero across 22 modules | PASS |
| Legacy hygiene inventory | Five excluded files, 159 matching source lines and 170 literal occurrences | DOCUMENT |
| Sealed law-ID literals | 96/96 tested variants rejected | PASS |
| Development law-ID literals | 96/96 tested variants rejected | PASS |
| Sensitive oracle access | Multiple prohibited accesses accepted | FAIL |
| All eight strict probes individually veto | 8/8 synthetic failure fixtures rejected | PASS |
| Query-batch tolerance | Exactly 0.0 passed to probe | PASS |
| Negative affine activation | Enabled | PASS |
| Excessive median ratio | Correctly rejected | PASS |
| Completely flat Probe 6 result | Correctly rejected | PASS |
| Noisy 10% improvement fixture | Incorrectly accepted | FAIL |
| Withheld NaN affine fixture | Incorrectly accepted | FAIL |
| Unauthorized execution API | 34/34 cases rejected | PASS |
| Unauthorized execution CLI | 34/34 cases rejected | PASS |
| Unauthorized/missing/mismatched truth tiers | 19/19 rejected before estimation | PASS |
| Active fresh suite registry | Empty | PASS |
| Read-only historical roster | Eight-law R5 roster accessible | PASS |
| Dedicated R7/R8 replay paths | Retained by source inspection, full replay not executed | LIMITED |
| Retired generator source hashes | 9/9 exact | PASS |
| Current retired manifest recomputations | 7/9 exact | PARTIAL |
| Historical dependency reconstruction | 9/9 locked digests reproduced | PASS |
| R9 generator and guard hashes | 3/3 exact against M:22–24 | PASS |
| R9 manifest hashes | 2/2 recomputed exactly | PASS |
| Generated random-stream identifiers | 10,368 distinct out of 10,368 | PASS |
| Split-to-split codebooks | Zero normalized intersections | PASS |
| Split-to-split assertion tokens | Zero intersections | PASS |
| R1–R8/Power assertion separation | Earlier-round intersections remain | FAIL |
| Implementor-visible secrecy | Two restricted-unit references require redaction | FAIL |
| Authoritative source lock | Superseded ledger, untracked candidate files | FAIL |

The finite-benchmark denominator claims in P:47 are numerically reasonable as descriptive operating characteristics. Zero failures in 152 independent trials gives a one-sided 95% upper probability bound of approximately 1.95%. Eight successes in eight trials gives a lower bound near 68.77%. These values do not establish a universal zero-error guarantee.

---

# 5. Required remediation before reconsideration

The following work is required for a new Gate 1b decision.

| Priority | Required closure |
|---|---|
| P0 | Remove encounter count, chronology, availability and unintended single-system shortcuts. |
| P0 | Repair numeric token signatures and unit-blind recovery. Implement genuine syntax-preserving controls. |
| P0 | Complete tokenizer inventory and restore all-local per-word parity. |
| P0 | Complete prior-round lexical separation and redact the remaining restricted document references. |
| P0 | Separate practical overlap detection from structural identification, with explicit operational precedence. |
| P0 | Remove validation-dependent partition decisions, repair crossover handling and align unsupported-region assumptions with the oracle. |
| P0 | Establish sparse-boundary-valid inference and close the identified-set scoring loophole. |
| P0 | Close sensitive oracle-access gaps and enforce the exact mandatory probe criteria. |
| P1 | Resolve Stage-A/B calibration defects, permutation validity, RMST tie handling, interaction compression and all remaining scoring ambiguities. |
| P2 | Correct numerical and documentation overclaims, reproduce the historical dependency ledger, and reconcile the Stage 6 fixture at its registered milestone. |
| Governance | Remint affected candidate references, synchronize the authoritative ledger and produce a clean tracked source snapshot for independent review. |

The verified oracle improvements should be preserved during remediation. Any generator revision affecting chart rendering or the underlying population requires fresh manifest computation and repeat shortcut verification before approval.

---

# 6. Final disposition

**`[VETO: R9_DEV_UNLOCK]` remains active.**

The mandatory conditions in H:45–50,119 and P:135 are unsatisfied. Multiple independent P0 and P1 findings remain, including newly demonstrated counterexamples to the asserted absence of shortcuts, structural identification consistency, fold isolation, confidence validity and executable scoring enforcement.

The candidate's clean-source and authoritative-ledger requirements are also incomplete.

| Authorization | Astra disposition |
|---|---|
| `adv_r9_dev` development access | **BLOCKED** |
| `adv_r9_sealed` estimator execution | **BLOCKED** |
| Retired sealed-suite estimator execution | **PERMANENTLY PROHIBITED** |
| Read-only oracle remediation verification | Permitted under the existing audit restrictions |
| Milestone 1b external sign-off | **WITHHELD** |

**Astra Audit #1b concludes with BLOCK. No development unlock is authorized.**