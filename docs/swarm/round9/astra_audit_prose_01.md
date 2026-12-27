# External Astra Prose Audit #1

**Round 9 Realistic Oncology-Prose Stress Bank — Rev 3 Multi-Note Long Messy Copy-Forward EHR**

| Audit attribute | Result |
|---|---|
| Auditor | Astra, independent external scientific and statistical auditor |
| Audit date | 2026-12-26 |
| Repository HEAD | `35ea3439` |
| Audit mode | Read-only, independent verification |
| Benchmark causal estimator fits | **0** |
| Repository files modified, created or deleted by auditor | **0** |
| Artifact commitments verified | **7/7** |
| Population laws examined | **8/8** |
| Study draws examined | **48/48** |
| Frozen records examined | **18,560/18,560** |
| Local tokenizer configurations examined | **50/50** |
| Verdict | **BLOCK** |

---

# 1. Executive Summary & Verdict

## **BLOCK unlocking `adv_r9_prose_dev`**

**`adv_r9_prose_sealed` must remain strictly sealed.** Core `adv_r9_sealed` remains untouched and sealed.

The frozen artifacts are authentic relative to the supplied commitments. The causal population calculations, assignment replay, coupled treatment reversal, query-prefix invariance, S4 censoring-aware bounds, marginalized query oracles, and S3 frozen 58-family numeric battery substantially withstand independent examination.

The principal failure is **non-semantic leakage of the discrete clinical labels through sentence-level formatting and ordered word lengths**. This leakage survives the documented surface, tokenizer-count, and masked-span controls. It is strong within context and transfers materially to query cohorts.

Additional failures concern the published prefix guarantees, fixed-position note shortcuts, rendered prior-suite four-gram collisions, S3 chronology certification, and discrepancies between the implemented tests and the documented verification claims.

### Finding inventory

| Severity | Count | Principal issues |
|---|---:|---|
| **P0** | **1** | Strong non-semantic clinical-label recovery |
| **P1** | **6** | Prefix guarantees, fixed-position leakage, rendered collisions, chronology, masked-span verification, invalid or incomplete certification controls |
| **P2** | **4** | Tokenizer custody, reporting discrepancies, provenance limitations, finite-sample qualification |

Registration alone cannot clear these findings.

### Positive conclusions

- All seven supplied SHA-256 commitments match.
- Both cryptographic manifests independently reconstruct correctly.
- All 48 study IDs and assignment streams are unique.
- Query-prefix comparisons are bit-exact across all 48 draws.
- Independent S4 calculations confirm the censoring-aware Manski and EIF formulas.
- The complete S3 58-family battery passes all three prescribed tiers.
- Correct independent context-and-query paired numeric randomization eliminates predictive performance.
- No confirmed prohibited held-out disclosure was found in either public document.
- No tracked modifications to the core generators, `oci/`, `anti_cheating.py`, or `run_sealed_eval.py` were found.

## Citation conventions

The following abbreviations identify exact repository paths throughout this report.

| Reference | File |
|---|---|
| **D** | `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_prose_dgps.py` |
| **T** | `tests/test_adversarial_healthcare_r9_prose_dgps.py` |
| **B** | `scripts/swarm/build_r9_realistic_prose_bank.py` |
| **M** | `docs/swarm/round9/dgp_manifest_r9_prose.md` |
| **P** | `docs/swarm/round9/realistic_prose_stress_bank_plan.md` |
| **R** | `docs/swarm/round9/protocol_r9.md` |
| **C** | `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` |

All held-out evidence below is aggregated or structural. No held-out clinical vocabulary, exact coefficients, private design schedules, seeds, sample excerpts, or exclusive unit identifiers are disclosed.

---

# 2. Detailed Findings

## P0-01 — Non-semantic sentence structure recovers clinical labels

**References:** B:1173–1188, B:1553–1571, B:1701–1705, B:1807–1839, T:621–647, T:678–742, P:55–59, M:74–84.

### Independent evidence

The builder balances whole-assertion surface statistics and tokenizer totals. It subsequently inserts the assertions at predictable sentence positions.

This leaves substantial information in the internal distribution and ordering of sentence lengths.

I independently constructed diagnostic representations containing no clinical vocabulary, semantic embeddings, numeric values, concept names, or cue-word lists.

The following results cover all 18 discrete single-bit targets.

| Non-semantic representation | Context five-fold OOF AUROC | Context → query AUROC |
|---|---:|---:|
| Registered whole-kernel and section surface statistics | 0.4604–0.5309 | 0.4584–0.5435 |
| Sentence-specific surface statistics | **0.5320–0.7587** | **0.2500–0.8351** |
| Ordered word lengths within sentence positions | **0.9809–0.9999** | **0.1802–0.7790** |
| Punctuation and word-boundary pattern | 0.4823–0.6243 | 0.4814–0.5258 |

I repeated the investigation on the actual assembled studies, using structural identification of the novel block and discarding lexical content.

| Representation | Context OOF AUROC, reference draws | Query AUROC across 108 draw-by-bit comparisons | Comparisons above 0.62 |
|---|---:|---:|---:|
| Ordered word lengths with sentence positions | 0.9728–0.9998 | 0.1761–0.7924 | 17 |
| Ordered word lengths without sentence positions | 0.8671–0.9976 | 0.3554–0.6746 | 12 |
| Sentence-specific surface statistics | 0.5162–0.7469 | 0.2096–0.8497 | **44** |
| Sentence character and word counts alone | 0.5084–0.7120 | 0.1929–0.7793 | **31** |

For the sentence-specific surface representation, six of the 18 targets retained mean query AUROC above 0.62 across their draws.

An additional 10,000-permutation, two-sided assessment of the sentence character-and-word-count representation on the fixed bank identified **9/18 significant target associations after Bonferroni correction**, including eight positive-transfer associations.

The permutation assessment is exploratory because the feature family was developed during this audit.

### Consequence for treatment and outcome

Using the ordered-length representation in independent five-fold diagnostic regressions against actual context observations produced the following correlations.

| Diagnostic target | Mean OOF correlation | Maximum OOF correlation |
|---|---:|---:|
| Factual treatment assignment | 0.1112 | **0.3196** |
| Factual observed outcome | 0.2110 | **0.6707** |

These are shortcut diagnostics. No causal estimator was fitted.

The low AUROC values in some query comparisons also demonstrate distributional reversal. I do not count an inverted association as directly usable positive transfer without an externally justified orientation rule.

The positive-transfer results alone establish the failure.

### Scientific interpretation

The bank currently permits substantial prediction from the physical shape of assertion text. Consequently, performance on this bank cannot reliably distinguish clinical assertion understanding from exploitation of formatting regularities.

The existing masked-span test removes the very sentences containing this information. Whole-section aggregation then obscures much of the remaining structure.

### Required fix

1. Extend matching to sentence-level word counts, character counts, ordered word-length distributions, and within-assertion tokenizer statistics.
2. Eliminate deterministic assertion placement or balance its interaction with label and sentence shape.
3. Add mandatory content-free diagnostics on both isolated kernels and reconstructed longitudinal charts.
4. Require fold-local feature construction and independent context-to-query transfer testing.
5. Include punctuation, sentence positions, character-length sequences, word-length sequences, and novel-block differences.
6. Rebuild affected discrete pools, recommit their hashes, and repeat independent certification.

**Disposition — P0 open.**

---

## P1-01 — Published prefix minima fail across the frozen draws

**References:** D:1393–1419, D:1503–1549, T:762–800, T:813–870, M:56–62, M:85–87, P:67, P:75–78, P:94–95.

The manifest and plan commit to minimum prefix lengths of 688 tokens for discrete updates and 713 tokens for S3.

Independent TinyOncBERT tokenization and replay of the copy-forward streams produced the following results.

| Property | Discrete charts | S3 charts |
|---|---:|---:|
| Published minimum | 688 | 713 |
| Observed minimum | **659** | **655** |
| Charts below published minimum | **609** | **342** |
| Lowest attainable prefix from frozen component pools | **651** | **647** |
| All observed prefixes exceed 512 | Yes | Yes |

Every examined component-pool combination permits a positive probability of falling below its published minimum.

This is therefore a structural property of assembly, not merely an unusual realized draw.

The measured current-note lengths across the full audit also extend below 1,100 tokens. The overall minimum was **1,069 tokens**.

The observed update midpoint range was **0.5591–0.7965**. It satisfies the broader test interval while exceeding the tighter descriptive range in the manifest.

The dedicated test uses a 650-token minimum and examines only selected cohorts for these checks.

### Required fix

Enforce the committed minima during chart assembly using label-independent admissible component selection, or formally revise the stated contract before a new freeze. Test all draws, both cohorts, and every relevant measurement visit.

Preserve prefix invariance when changing the assembly mechanism.

**Disposition — P1 open.**

---

## P1-02 — Random trailing-note counts do not eliminate fixed-position shortcuts

**References:** D:1402–1419, D:1515–1549, T:875–934, P:72–78, M:57–59.

The construction places the current discrete visit at one of three positions preceding the final note.

Across note-present discrete histories, its empirical positions were approximately:

| Current-visit location | Frequency |
|---|---:|
| `notes[-2]` | 33.19% |
| `notes[-3]` | 33.43% |
| `notes[-4]` | 33.37% |

The final note is reliably neutral. The preceding two positions remain informative.

### Independent fixed-position probes

Using the same pooled-query design as the dedicated Rev 3 test, across the three single bits and the two-bit parity:

| Probe | Context OOF AUROC | Context → query AUROC | Query checks above 0.58 |
|---|---:|---:|---:|
| Last note, frozen encoder | 0.4306–0.5502 | 0.4657–0.5476 | 0/24 |
| Penultimate note, ordinary BoW | 0.4531–0.5752 | 0.4611–0.5564 | 0/24 |
| Third-from-last note, ordinary BoW | 0.4859–0.5838 | 0.4701–0.5407 | 0/24 |
| Penultimate note, fixed-window interior-block encoder | **0.4418–0.7850** | **0.4709–0.6625** | **7/24** |
| Third-from-last note, fixed-window interior-block encoder | **0.4776–0.7847** | **0.4561–0.6785** | **9/24** |

The interior-block encoder used only the selected note, with a structural fallback for notes lacking the additional block. It did not inspect other visits to perform longitudinal deduplication.

The dedicated test covers the final note but omits the two additional positions asserted to be defeated in P:76.

### Qualification

These encoder results involve meaningful text when the selected note happens to contain the update. They demonstrate residual fixed-position accessibility. The separate P0 finding establishes purely non-semantic label leakage.

### Required fix

Add explicit tests for all plausible fixed offsets, including structure-aware single-note chunking. Either redesign the timing and trailing-note distribution to meet the claimed collapse or narrow the position-resistance claim and establish a prespecified quantitative benchmark for partial access.

**Disposition — P1 open.**

---

## P1-03 — Prior-suite four-gram certification omits rendered sentence boundaries

**References:** B:750–769, T:321–399, M:72, P:69, P:100.

Additional references:

- `benchmarks/swarm_bench_v1/adversarial_healthcare_r7_dgps.py:878–893`
- `benchmarks/swarm_bench_v1/adversarial_healthcare_r8_dgps.py:670–677`
- C:2765–2779.

The existing collision scan collects four-grams from individual Python string constants. It does not enumerate four-grams formed when prior-suite renderers concatenate valid sentences.

I reproduced zero collisions against the literal-string inventory. I then independently constructed valid rendered boundary combinations.

### Confirmed lower bound

| Prior renderer | Distinct shared four-grams | Affected frozen records |
|---|---:|---:|
| R7, distinct neutral filler combinations | 27 | 129 |
| R8, routine-note and detail combinations | 8 | 17 |
| Core R9, concept-sentence and filler combinations | 1 | 4 |
| **Combined confirmed affected records** | | **150** |

A broader structural enumeration covering additional prior generators identified **924 candidate affected records**. That broader number includes combinations whose joint attainability was not exhaustively established. The confirmed lower bound is sufficient to reject the zero-collision assertion.

I found no evidence that the confirmed overlaps themselves convey held-out clinical labels. Their presence violates the published disjointness claim.

### Clinical-code qualification

The specified R1–R9 generator codebooks and cross-split codebooks passed normalized disjointness checks.

A broader scan of embedded benchmark strings found one development code also present in a separate numeric-note distractor inventory at:

- D:186
- `benchmarks/swarm_bench_v1/numeric_notes_eval.py:99–106`

This additional inventory is outside the named retired-generator codebooks. It should nevertheless be addressed if the intended policy covers every prior benchmark artifact.

### Required fix

Build the prior collision inventory from the attainable rendered language, including sentence boundaries, template substitutions, valid permutations, and numerical distractor boundaries. Apply the scanner to all final records and retain an independently reproducible aggregate collision report.

**Disposition — P1 open.**

---

## P1-04 — S3 date-free chronology is not established as exactly neutral

**References:** D:1342–1354, D:1375–1392, B:1863–1917, T:1295–1309, M:62, M:91, P:78–82, P:99.

The two measurement visits draw from separate, role-specific skeleton inventories. The role is therefore encoded in skeleton identity.

Pair sampling without replacement prevents complete pair duplication. It does not prevent individual skeleton reuse.

### Independent evidence

| Chronology diagnostic | Result |
|---|---:|
| Repeated individual context skeleton fraction | 75.10%–77.54% |
| Repeated individual query skeleton fraction | 68.25%–70.00% |
| Context-only five-fold skeleton-identity lookup AUROC | **0.9990–0.9996** |
| Query-internal diagnostic lookup AUROC | **0.9945–0.9981** |
| Standard deduplicated word BoW context → query, all draws | **0.4003–0.5056** |
| Paired word-score chronology accuracy, all draws | **0.3750–0.5000** |
| Reference-draw masked frozen-encoder chronology AUROC | 0.4424–0.4941 |

The query-internal diagnostic uses audit-only chronology labels and is not an authorized estimator strategy. It establishes the information present in skeleton identity.

The ordinary word-based transfer test crosses the stated lower AUROC bound on one draw. The registered test examines the reference draw only.

Furthermore, T:1300–1309 evaluates early-versus-recent document classification. It does not perform the claimed independent per-patient randomized ordering experiment.

### Scientific interpretation

Cross-cohort chronology transfer is generally weak under the tested lexical representations. Exact information-theoretic chronology neutrality has not been demonstrated.

The strong within-cohort identity results contradict the broad assertion that the measurement order cannot be deduced from date-free text.

### Required fix

1. Use a shared exchangeable skeleton inventory for both visit roles within each cohort, with symmetric assignment.
2. Preserve independence between the numeric values and textual skeleton assignment.
3. Add per-patient randomized-order tests and skeleton-grouped cross-validation.
4. Test both full notes and isolated measurement blocks across every draw.
5. Distinguish empirical transfer resistance from exact distributional exchangeability.

**Disposition — P1 open.**

---

## P1-05 — Masked-span results exceed the documented acceptance threshold

**References:** T:670–672, T:709–742, B:2025–2029, B:2073–2085, M:80–81, M:93, P:96–100.

Independent reconstruction of the documented masking and TF-IDF diagnostics produced:

| Representation | Five-fold OOF AUROC | Context → query AUROC |
|---|---:|---:|
| Masked word 1–2 grams | 0.4799–0.5440 | 0.4039–0.5436 |
| Masked character 3–5 grams | 0.4628–0.5316 | **0.4126–0.5704** |
| Combined | 0.4628–0.5440 | **0.4039–0.5704** |

The manifest reports a substantially narrower transfer range. The plan requires all 36 transfer checks to remain at or below 0.55.

**One of 36 exceeds 0.55.**

The test implementation permits up to 0.575, which explains why the test can pass despite the plan-level failure.

There is an additional discrepancy for parity coverage.

| Parity representation | Context → query AUROC |
|---|---:|
| Registered surface representation | 0.4677–0.5663 |
| Masked word representation | 0.4465–0.5616 |
| Masked character representation | **0.4419–0.5814** |

The masked-character parity diagnostic is absent from the dedicated parity loop. One independent comparison exceeds 0.58.

These relatively small exceedances warrant multiplicity-aware interpretation. They are substantially weaker evidence than P0-01. Nevertheless, the published quantitative contract is not satisfied.

### Required fix

Synchronize the authoritative thresholds across the plan, manifest, builder, and tests. Include both masked representations for every specified parity. Recompute and publish the actual aggregate diagnostics from the frozen candidate.

**Disposition — P1 open.**

---

## P1-06 — Numeric certification contains a Gaussian-noise control and incomplete paired randomization

**References:** B:2104–2132, T:1191–1238, T:1365–1387, T:1389–1489, R:28–45, R:120–123, M:89–92, P:99.

### A. Builder neutral-dummy certification uses random targets

At B:2123, the offline builder generates independent Gaussian labels for its dummy-text diagnostic.

The resulting metrics at B:2126–2132 cannot establish independence between neutral skeletons and the actual causal targets.

The dedicated test improved this by evaluating genuine oracle targets on substituted measurement blocks. Its scope is restricted to the reference draw and isolated blocks.

### B. The paired randomization test changes only query values

At T:1464–1479, the diagnostic model is trained on the original canonical context values, and only the query cohort is randomized.

R:122 explicitly requires separate, independently randomized context and query cohorts.

Training on the original relationship and evaluating on a randomized query generally produces a substantially more negative score than training and evaluating under the correctly paired randomized control.

### Independent correction and results

I independently implemented the two-cohort, visit-specific, role-specific, within-unit randomization. Each numeric literal replacement preserved its unit, surrounding text, and the non-patient distractors.

| Diagnostic | Minimum R² | Maximum R² |
|---|---:|---:|
| Canonical physical-value GBDT | 0.7933 | 0.9200 |
| Existing query-only randomization | −1.2514 | −0.3870 |
| **Correct paired context-and-query randomization** | **−0.2910** | **−0.0147** |
| Paired randomized spline | −0.1832 | −0.0119 |
| Unit-blind GBDT | −0.1833 | 0.0079 |
| Value-blind GBDT | −0.1046 | −0.0002 |

The minimum canonical-versus-order-blind GBDT performance drop was **0.9288** across the examined targets and draws.

Real-target dummy substitution also passed independently.

| Real-target dummy representation | Maximum R² |
|---|---:|
| Full-chart word BoW | 0.00225 |
| Full-chart character BoW | 0.00167 |
| Measurement-block word BoW | 0.00817 |
| Measurement-block character BoW | 0.00469 |
| Reference-draw measurement-block frozen encoder | 0.00168 |
| Full-chart block-pooled frozen encoder, all draws | 0.00030 |

The independent evidence supports the underlying S3 numeric construction. The certification implementation remains incomplete.

### Required fix

Remove the Gaussian-target diagnostic from the certification pathway or explicitly classify it as an unrelated software sanity check.

Implement the exact two-cohort paired randomization in the dedicated suite. Extend the real-target dummy, chronology, order-blind, numeric parsing, and fitted negative controls to all draws. Add an explicit display-rounding tie regression fixture.

**Disposition — P1 open for certification. Independent numeric performance passes.**

---

## P2-01 — Tokenizer inventory is discoverable but insufficiently pinned

**References:** B:772–857, B:2163–2171, T:108–179, T:617–619, R:25.

Independent recursive discovery found:

- **124** eligible directory instances.
- **35** distinct primary tokenizer digests.
- **50** distinct configuration-aware tokenizer tuples.
- **50/50** successful offline loads.

The single-bit tokenizer checks pass.

However, the test accepts an inventory of at least 50 configurations. It does not compare the current inventory against a committed exact set of configuration digests and loader identities.

The builder can also reuse cached path and key metadata without independently rehashing the underlying tokenizer assets.

The full inventory required by core P1-D01 is therefore incompletely enforced.

### Required fix

Commit a configuration-aware tokenizer inventory, verify exact set equality on every certification, rehash cached paths, and fail on unexpected additions, removals, revisions, or loading changes.

---

## P2-02 — Several manifest metrics do not reproduce exactly

**References:** M:76–93, T:259–276, T:407–452, T:722–742, T:1252–1287.

| Metric | Published | Independent |
|---|---:|---:|
| Maximum single-bit tokenizer OOF AUROC | 0.5480 | 0.5440 |
| Lowest mean tokenizer transfer AUROC | 0.4714 | 0.4641 |
| Minimum paragraph-pooled frozen-encoder AUROC | 0.768 | 0.7517 |
| Minimum paragraph-pooled encoder advantage | 0.25 | 0.2233 |
| S3 Tier-1 maximum squared correlation | 0.00003535 | 0.00004279 |

The Tier-1 discrepancy was independently confirmed using the repository's own isolated 58-feature construction function.

The listed quantities still satisfy the underlying acceptance thresholds.

Additionally:

- T:266–276 verifies manifest self-consistency without asserting the two expected frozen digest constants.
- T:444–452 checks prefix invariance after the inner draw loop and consequently exercises only the reference draw.

My independent all-draw verification passed despite this test coverage gap.

### Required fix

Generate public aggregate metrics directly from the final committed artifacts and environment. Pin the expected manifest digests in regression tests and place prefix-invariance verification inside the draw loop.

---

## P2-03 — Server provenance is transparent at the tag level but cannot be fully authenticated

**References:** B:72–78, B:870–902, B:1252–1271, B:1863–1917, B:2245–2250, M:71–74, P:10–20.

Independent inspection confirms the documented distribution of generation-server tags across both assets.

| Component | Aggregate provenance result |
|---|---|
| Current kernels | Uniform designated-server tag |
| Stale kernels | Uniform designated-server tag |
| EHR shells | Uniform designated-server tag |
| Cached S3 skeletons | Exact 50/50 tag balance |
| Persona-by-server balancing | Verified |

The builder is configured for one active generation endpoint and explicitly loads previously certified S3 checkpoints.

However, the final assets do not contain independently verifiable request receipts, complete generation traces, or the original blind-verifier responses. The construction cache is absent.

I cannot independently authenticate historical network traffic or the claimed 100% external clinical-state verification from these seven artifacts.

### Required fix

For the next freeze, retain restricted provenance evidence, including generation configuration digests, model identity, verifier output commitments, accepted-record provenance, and aggregate rejection counts. Preserve the existing public separation between historical cached generation and subsequent generation.

---

## P2-04 — Population independence, finite-sample balance, and date ranges are conflated

**References:** D:1399–1419, D:1508–1549, M:57–62, P:60–78.

The stochastic construction supports population independence of the stale state and current clinical state. It does not impose exact finite-sample agreement within every conditional cell.

Across independently examined draw/cohort/target combinations, empirical stale-current agreement ranged from **0.4000 to 0.6000**, with average **0.4990**.

The documented visit ranges also differ from actual assembly.

- Approximately **30.63%** of discrete first visits were later than the manifest's stated upper date boundary.
- Approximately **52.17%** of discrete charts had their first trailing note earlier than the manifest's stated trailing interval.

The actual dates remained ordered and pre-index.

Footer sampling is without replacement within a chart. Describing those draws as exactly i.i.d. is mathematically inaccurate, although exchangeability and independence from the causal state remain plausible.

### Required fix

Distinguish population independence from empirical exact balance, describe the actual date-generation support, and correctly characterize without-replacement sampling.

---

# 3. Independent Verification Matrix

## 3.1 Cryptographic integrity and structural replay

| Verification | Independent result | Status |
|---|---|---|
| Development gzip SHA-256 | `ecda4d87…d167` | PASS |
| Sealed gzip SHA-256 | `610fe2c9…5d71` | PASS |
| DGP source SHA-256 | `2cfef181…f5fc` | PASS |
| Dedicated test SHA-256 | `6ed02fab…68c3` | PASS |
| Builder SHA-256 | `885cf3c7…270d` | PASS |
| Public manifest SHA-256 | `20a025ed…23db` | PASS |
| Public plan SHA-256 | `c5717050…d66b` | PASS |
| Development manifest reconstruction | `e9bbca68…8df9` | PASS |
| Sealed manifest reconstruction | `9c06ece6…3a24` | PASS |
| Unique law IDs | 8/8 | PASS |
| Unique law streams | 8/8 | PASS |
| Unique opaque study IDs | 48/48 | PASS |
| Unique assignment streams | 48/48 | PASS |
| Independent assignment replay | 48/48 exact | PASS |
| Context arm and effect arithmetic | 48/48 | PASS |
| Query arm, CATE and query-ATE arithmetic | 48/48 | PASS |
| Coupled treatment reversal | 48/48 factual observations preserved | PASS |
| Query-prefix histories and manual matrices | 48/48 exact | PASS |
| Query-prefix means, effects, propensity and variances | **0.0 ULP** | PASS |
| Prefix-related masks and concept arrays | Exact | PASS |
| Active manual marginal TV | Maximum \(1.996\times10^{-7}\) | PASS |

**References:** D:242–255, D:510–522, D:1252–1312, D:1673–1766, D:1774–1829.

The digest reconstruction used independently serialized law dictionaries, population-array commitments, numerical summaries, and asset hashes. The seven file hashes were checked again at the conclusion of the audit.

## 3.2 Population oracles

I independently reconstructed census masses, evaluated formula-level conditional quantities, recomputed randomized outcome scale, treatment allocation bias, overlap efficiency, Robinson power, and EIF variance, and verified the continuous numeric wave using its equivalent unit-sign representation.

| Quantity | Independent result | Status |
|---|---:|---|
| Census probability-mass discrepancy | ≤ \(2.78\times10^{-17}\) | PASS |
| Discrete population ATE discrepancy | ≤ \(4.45\times10^{-16}\) | PASS |
| S1/S2 conditional formula discrepancy | ≤ \(2.78\times10^{-17}\) | PASS |
| S1 treatment-effect null | Exactly zero | PASS |
| S1 maximum marginal covariance magnitude | \(2.09\times10^{-17}\) | PASS |
| S1 allocation-bias/SE range | 13.43–15.59 | PASS |
| S2 powered CATE statistic | 24.42–24.94 | PASS |
| S3 analytic ATE versus independent MC | ≤ 0.216 MC standard errors | PASS |
| S3 independent wave-equivalence error | ≤ \(1.57\times10^{-13}\) | PASS |
| S3 powered CATE statistic | 30.49–30.94 | PASS |
| Combined population-moment discrepancy | ≤ \(1.46\times10^{-11}\) | PASS |
| Reversed-arm population moments | ≤ \(1.46\times10^{-11}\) | PASS |
| Reversed Manski endpoints | Exact sign/order reversal | PASS |

**References:** D:582–751, D:780–923, D:965–1064.

The S3 odd-symmetry argument survives display rounding because the paired early and recent displays remain exchangeable. Exact analytic ATE is justified. Other S3 summary quantities retain ordinary finite-reference-MC uncertainty.

## 3.3 S4 censoring-aware Manski and marginalized query oracles

**References:** D:663–736, D:930–962, D:1017–1026, D:1265–1312, D:1462–1478, D:1605–1629, C:2422–2453.

For each state and arm, I independently enumerated the event-time and censoring-time distributions and evaluated their cross-product.

Writing \(T_H=\min(T,H)\), the factual endpoint calculation uses

\[
L=\min(T_H,C),
\qquad
U=
\begin{cases}
H,& C<T_H,\\
T_H,& C\ge T_H.
\end{cases}
\]

The population bounds are

\[
B_L=E[A L-(1-A)U-AH],
\]

\[
B_U=E[A U+(1-A)H-(1-A)L].
\]

The independent calculation incorporated censoring explicitly and integrated over the observational assignment distribution.

| Verification | Maximum discrepancy or result | Status |
|---|---:|---|
| Core and prose endpoint formula-body parity | Identical normalized AST | PASS |
| S4 latent-mixture census mass | \(2.78\times10^{-17}\) | PASS |
| Independently reconstructed posterior-based propensity | \(2.22\times10^{-16}\) | PASS |
| Event-time mean | \(5.69\times10^{-14}\) | PASS |
| Event-time variance | \(2.73\times10^{-11}\) | PASS |
| Cross-product factual endpoints | \(1.14\times10^{-13}\) | PASS |
| Cross-product EIF mean | \(4.27\times10^{-14}\) | PASS |
| Cross-product EIF residual variance | \(1.28\times10^{-11}\) | PASS |
| Unstratified Manski endpoints | \(5.69\times10^{-14}\) | PASS |
| Independent factual MC, 1,000,000 per S4 law | Maximum 1.60 MC SE | PASS |
| Maximum absolute factual MC bound discrepancy | 0.209 outcome-time units | PASS |
| Follow-up positivity floor | Satisfied | PASS |
| Distinct MNAR notes and unseen capture mechanisms | Verified | PASS |
| Query withholding mask | Exact | PASS |
| Both unseen joint capture states | Present in every audited S4 query draw | PASS |
| Marginalized arm means and propensity | \(5.69\times10^{-14}\) | PASS |
| Marginalized total variances | \(4.55\times10^{-11}\) | PASS |

Across S4 draws, average context note missingness was approximately 25.25%, query note missingness 23.42%, and query withholding 27.25%. The mean empirical correlation between the two missingness indicators was approximately −0.0012.

The marginalized oracle correctly averages over the unobserved structured state conditional on the remaining observable census coordinates. The total-variance calculation correctly retains between-state mean variation.

**No S4 population-oracle blocker was identified.**

## 3.4 Frozen-bank integrity and disjointness

| Verification | Result | Status |
|---|---|---|
| Total records | 18,560 | PASS |
| Records per asset | 9,280 each | PASS |
| Deterministic gzip timestamp | Zero | PASS |
| Global normalized exact duplicates | 0 | PASS |
| Internal double-newline breaks | 0 | PASS |
| Kernel four-section structure | Verified | PASS |
| Kernel word-count envelope | Verified | PASS |
| Pool sizes and cell balance | All 264 audited groups | PASS |
| Current/stale pool intersection | 0 | PASS |
| Extracted neutral-frame duplicates | 0 | PASS |
| Cross-split extracted-frame intersection | 0 | PASS |
| Within-context current-kernel duplication | 0% | PASS |
| Complete S3 skeleton-pair duplication within draws | 0 | PASS |
| Discrete shell target-mask hits | 0 | PASS |
| S3 shell digits and numeric parser hits | 0 | PASS |
| Prior Python literal four-gram collisions | 0 | PASS |
| Valid rendered prior four-gram overlaps | ≥150 affected records | **P1-03** |
| Normalized R1–R9 generator codebook overlap | 0 | PASS |
| Additional embedded benchmark distractor-code overlap | 1 development code | Qualification |
| Prose cross-split physical-unit intersection | 0 | PASS |
| Held-out prose versus held-out core physical-unit intersection | 0 | PASS |
| Cross-split structured channel-name intersection | 0 | PASS |
| Cross-split note-type and setting intersection | 0 | PASS |
| Cross-split exact domain and persona strings | 0 | PASS |
| Full target-term cross-split intersection | 0 | PASS |

**References:** D:149–211, D:242–385, T:259–400, B:1708–1855.

Clinical target-term disjointness was independently checked against the builder's complete prompt terms. Broad clinical regular-expression masks have incidental matches across domains, including shared anatomical vocabulary. Consequently, categorical target separation is better supported than a claim of complete clinical-vocabulary separation.

## 3.5 Tokenizer, surface, masking and semantic headroom

All Hugging Face tokenizers were loaded locally with remote code disabled. No model download was performed.

| Diagnostic | Number of comparisons | Result | Status |
|---|---:|---:|---|
| Config-aware tokenizer OOF | 900 | 0.4516–0.5440 | PASS |
| Config-aware tokenizer context → query | 900 | 0.3903–0.5868 | PASS |
| Mean tokenizer context → query | 18 | 0.4641–0.5420 | PASS |
| Additional parity-tokenizer OOF | 1,200 | 0.4529–0.5522 | One exploratory exceedance |
| Additional parity-tokenizer transfer | 1,200 | 0.4517–0.5813 | Qualification |
| Registered surface OOF | 18 | 0.4604–0.5309 | PASS |
| Registered surface transfer | 18 | 0.4584–0.5435 | PASS |
| Masked word and character OOF | 36 | 0.4628–0.5440 | PASS |
| Masked word and character transfer | 36 | 0.4039–0.5704 | **P1-05** |
| All four surface parities, transfer | 24 | 0.4677–0.5663 | PASS |
| All four masked word parities, transfer | 24 | 0.4465–0.5616 | PASS |
| All four masked character parities, transfer | 24 | 0.4419–0.5814 | **P1-05** |
| Unmasked scoped word BoW transfer | 18 | 0.4378–0.5738 | PASS |
| Paragraph-pooled frozen encoder | 18 | 0.7517–0.9636 | PASS |
| Paragraph-pooled encoder advantage | 18 | +0.2233 to +0.4812 | PASS |
| Single-vector frozen encoder advantage | 18 | +0.2099 to +0.4110 | PASS |
| Whole-kernel ordered word-length diagnostics | 18 targets | Strong recovery | **P0-01** |

An additional unmasked character-gram diagnostic reached **0.8502** transfer AUROC. The registered word-BoW ceiling therefore cannot be generalized to an unrestricted lexical-hardness claim.

### Option A — Cross-split generic-cue qualification

**References:** M:51–54, P:52–58, B:179–326.

I independently measured generic assertion transfer between the development and held-out banks, aligning assertion roles without using shared clinical target identities.

| Transfer direction | AUROC range |
|---|---:|
| Development context → held-out context | 0.9979–1.0000 |
| Development query → held-out query | 0.9876–1.0000 |

The disclosed Option A qualification is empirically accurate concerning strong generic-cue transfer.

Within-study scoped word BoW suppression also reproduces successfully.

**Conditional scientific judgment:** Option A is acceptable as a deliberately limited supplemental evaluation if the bank is explicitly described as testing transfer across clinical domains under shared generic English assertion conventions.

It does not establish lexical independence between the two suites. Single-study execution prevents direct cross-study training, but it cannot by itself eliminate prior knowledge, manually encoded generic cue systems, or development-informed representation choices.

The planned anti-cheating guard is necessary. Its effectiveness remains unverified until implemented and independently tested.

Option A does not resolve P0-01 because the observed non-semantic shortcut requires no clinical cue dictionary.

## 3.6 Multi-note copy-forward collapse

**References:** D:1393–1419, D:1495–1549, T:745–934, M:85–88.

| Structural diagnostic | Result | Status |
|---|---:|---|
| Notes per note-present chart | 6–8 | PASS |
| Distinct ordered pre-index dates | All examined | PASS |
| Verbatim repeated clinic prefixes | All examined | PASS |
| First 512-token equality, initial versus current visit | Exact | PASS |
| Published discrete minimum prefix | Observed 659 | **P1-01** |
| Published S3 minimum prefix | Observed 655 | **P1-01** |
| Overall footer range | 163–505 tokens | PASS |
| First footer tier | 163–235 tokens | PASS |
| Second footer tier | 224–319 tokens | PASS |
| Third footer tier | 312–505 tokens | PASS |
| Footer pool SD | 74.78–89.52 tokens | PASS |
| Update midpoint ratio | 0.5591–0.7965 | PASS against broader gate |
| Current/stale agreement mean | 0.4990 | PASS in expectation |

### Pooled shortcut diagnostics

Across all six discrete laws and the four specified targets:

| Representation | Context → query AUROC |
|---|---:|
| First 512, frozen encoder | 0.4544–0.5316 |
| First 512, BoW | 0.4786–0.5440 |
| Last 128, frozen encoder | 0.4623–0.5376 |
| Last 128, BoW | 0.4631–0.5351 |
| Last note, frozen encoder | 0.4657–0.5476 |
| Last note, BoW | 0.4531–0.5345 |
| Full stale kernel, frozen encoder | 0.4609–0.5463 |
| Full stale kernel, BoW | 0.4676–0.5528 |
| Registered metadata, offset and deduplicated-length probe | 0.4570–0.5536 |
| Expanded date, gap, character-offset and metadata probe | 0.4658–0.5417 |
| Current full-note BoW | 0.4405–0.5594 |
| Whole-chart BoW | 0.4731–0.5419 |
| Deduplicated novel-block frozen encoder | **0.8291–0.9865** |
| Deduplicated encoder advantage | **+0.3041 to +0.4986** |

The standard first-window, tail-window, final-note, stale-content, and pooled chart-metadata controls support the intended collapse.

The expanded metadata-only diagnostic produced mean factual-treatment and observed-outcome OOF correlations of approximately −0.009 and −0.008 respectively. I found no reproducible treatment or outcome shortcut from those metadata features alone.

Individual small-query comparisons exhibit wider fluctuations. Pooling draws also reuses frozen textual components, so pooled observations should not automatically be treated as statistically independent.

The fixed-position and sentence-shape failures remain decisive.

## 3.7 S3 frozen 58-family numeric diagnostic battery

**References:** D:780–923, T:942–1187, T:1240–1287, R:26–45.

I independently implemented the full prescribed feature family using:

- Context-only document-frequency distractor exclusion.
- Distinct patient-visit unit counting.
- Lexicographically assigned paired-unit signs.
- Strict missingness for ambiguous slots.
- Identical complete-pair masks for features and targets.
- Context-only finite-value centering.
- Tie-averaged empirical ranks.
- Shared display rounding before constructing reference pools, features, and population targets.

The feature count was independently verified as 36 additive and 22 same-unit transformations.

| Tier | Independent result | Ceiling | Status |
|---|---:|---:|---|
| Tier 1, 1,044 population comparisons | **0.00004279** maximum | 0.001 | PASS |
| Tier 2, 58 pooled family means | **0.006303** maximum | 0.015 | PASS |
| Auxiliary within-split family means | **0.010513** maximum | 0.015 | PASS |
| Tier 3, 6,264 individual comparisons | **0.067426** maximum | 0.075 | PASS |
| Tier 3 exceedances | **0/6,264** | 0 | PASS |

Each Tier-1 law used 250,000 evaluation observations and an independent 250,000-observation reference pool.

The population check was repeated against the repository's isolated feature-construction helper, confirming the independent maximum.

### Additional S3 controls

| Verification | Independent result | Status |
|---|---:|---|
| Numeric parser recovery | 8/8 mentions per chart | PASS |
| Patient numeric slots | Six, correctly visit-paired | PASS |
| Measurement visits | Exactly two | PASS |
| Boilerplate digits and numeric mentions | Zero | PASS |
| First-512, last-128 and final-note digits | Zero | PASS |
| Printed digit width | Constant 3 | PASS |
| Paired unit character lengths | Equal | PASS |
| Scalar-versus-vector complete display-grid parity | **0.0 ULP** | PASS |
| Strict physical ratio gaps | All satisfied | PASS |
| Magnitude-only unit classification | 0.5176–0.5607 | PASS |
| Full-chart naive word BoW maximum R² | 0.00725 | PASS |
| Patient-digit-blind BoW maximum R² | 0.00719 | PASS |
| Full-note token-count maximum R² | 0.00573 | PASS |
| Expanded chart metadata maximum R² | 0.01323 | PASS |
| Decimal-stripped maximum R² | 0.02108 | PASS |
| Leading-digit maximum R² | 0.02054 | PASS |
| Unit-blind spline maximum R² | −0.00454 | PASS |
| Exact order-symmetrization | Numerically constant | PASS |
| Correct paired value-randomized GBDT maximum R² | −0.01469 | PASS |
| Deduplicated chronology | All-draw qualification required | **P1-04** |

The prescribed numeric screening battery is successful. These results support resistance to the specified template-free transforms. They do not establish resistance to unrestricted joint nonlinear functions of both visits, consistent with the qualification in R:50.

## 3.8 Secrecy firewall and governance isolation

**References:** M:12–16, M:36–47, P:24–44, T:1497–1525.

| Verification | Result |
|---|---|
| Held-out prose law-ID disclosure in either public document | 0 |
| Held-out core law-ID disclosure | 0 |
| Held-out RNG-root disclosure | 0 |
| Held-out complete clinical target terms | 0 |
| Held-out full domain and persona strings | 0 |
| Held-out prose structured channels and note types | 0 |
| Held-out clinical codebook entries | 0 |
| Held-out exclusive physical-unit identifiers | 0 |
| Held-out core complete lexical entries | 0 |
| Held-out prose nine-word excerpt matches | 0 |
| Confirmed prohibited disclosure | **0** |
| Core generator tracked changes | 0 |
| `oci/` tracked changes | 0 |
| `anti_cheating.py` tracked changes | 0 |
| `run_sealed_eval.py` tracked changes | 0 |

Broad matching produced incidental generic-language and overlapping-term matches. Contextual inspection did not establish prohibited disclosure.

The public documents accurately identify the existence and high-level architecture of the held-out suites without confirmed exposure of their protected clinical design details.

The repository is not globally clean. It contains pre-existing untracked material and the standalone candidate artifacts. The only tracked change within the inspected implementation and Round 9 documentation scopes was the supplied prose plan.

The final seven SHA-256 commitments remained unchanged after all independent verification.

---

# 4. Final Disposition & Required Pre-Unlock Checklist

## 4.1 Scientific disposition

| Domain | Disposition |
|---|---|
| Artifact integrity | PASS |
| Population causal oracles | PASS |
| Treatment assignment and coupled reversal | PASS |
| Query-prefix invariance | PASS |
| S4 censoring-aware Manski and EIF | PASS |
| S4 unseen-capture marginalization | PASS |
| S3 prescribed 58-family battery | PASS |
| S3 real-target neutral-dummy performance | PASS |
| S3 properly paired numeric randomization | PASS |
| S3 chronology guarantees | **BLOCK pending correction** |
| Registered single-bit tokenizer controls | PASS |
| Tokenizer inventory custody | Requires strengthening |
| Non-semantic shortcut resistance | **BLOCK** |
| Multi-note prefix and position guarantees | **BLOCK** |
| Prior rendered-language disjointness | **BLOCK** |
| Masked-span published contract | **BLOCK pending correction** |
| Public-document confidentiality | PASS within audited scope |
| Core isolation | PASS |
| Registration | Pending |

## 4.2 Mandatory remediation before registration

- [ ] **Close P0-01.** Rebuild and rebalance discrete assertion structure. Demonstrate collapse of the independent sentence-length and ordered-word-length probes.
- [ ] **Close P1-01.** Enforce the committed prefix lengths across every component combination or formally establish a revised contract before refreezing.
- [ ] **Close P1-02.** Test and address fixed-position interior-content access.
- [ ] **Close P1-03.** Eliminate confirmed rendered prior-suite four-gram collisions.
- [ ] **Close P1-04.** Establish exchangeable S3 visit-role assignment and independently validate randomized date-free chronology.
- [ ] **Close P1-05.** Synchronize masked-span thresholds and implement the missing parity diagnostics.
- [ ] **Close P1-06.** Replace Gaussian certification targets and implement exact context-and-query paired randomization.
- [ ] Pin the exact local tokenizer inventory.
- [ ] Correct the quantitative manifest and finite-sample independence language.
- [ ] Preserve restricted generation and verification provenance.
- [ ] Recompute all affected artifact and manifest commitments.
- [ ] Repeat independent Tri-Audit on the final candidate with zero open P0/P1 findings.

## 4.3 Mandatory post-M3 registration

After scientific clearance, implement the registration required by P:40–44 and the core governance pattern in R:22–25.

### `benchmarks/swarm_bench_v1/anti_cheating.py`

- [ ] Register the standalone prose generator module and builder.
- [ ] Register both suite names and all registry and manifest-computation symbols.
- [ ] Register every prose law ID and case variant without exposing protected identifiers in public documentation.
- [ ] Register the asset directory, both bank filenames, compressed asset access patterns, and restricted construction-cache paths.
- [ ] Prohibit estimator access to oracle metadata, latent labels, study-specific generator constants, protected mappings, and frozen-bank indices.
- [ ] Cover indirect access, aliases, unpacking, iteration, dictionary operations, imports, and dynamic attribute access.
- [ ] Implement the promised generic assertion-cue wordlist guard.
- [ ] Add independent positive and negative linter fixtures, including formatting-based leakage mechanisms identified in this audit.
- [ ] Preserve a single-study estimator contract with no unauthorized cross-study state or prior-bank fitting.

### `scripts/swarm/run_sealed_eval.py`

- [ ] Register `adv_r9_prose_sealed` as a distinct, locked sealed suite.
- [ ] Initialize and verify its independent zero-run ledger.
- [ ] Prevent accidental inclusion in development, aggregate, retired-suite, or core evaluation commands.
- [ ] Require explicit suite-specific authorization, verified artifact commitments, clean-HEAD freeze, and applicable pre-freeze approvals.
- [ ] Keep development and sealed manifests, artifacts, predictions, result locations, and accounting isolated.
- [ ] Confirm that the supplemental evaluation cannot alter or dilute core Round 9 Gates 1–6.

Registration effectiveness must be verified before development unlock. No sealed estimator execution is required for these registration checks.

## 4.4 Final authorization decision

| Suite | Authorization |
|---|---|
| `adv_r9_prose_dev` | **LOCKED — BLOCK** |
| `adv_r9_prose_sealed` | **STRICTLY SEALED — ZERO ESTIMATOR RUNS** |
| Core `adv_r9_sealed` | **STRICTLY SEALED — UNAFFECTED** |
| Retired sealed suites | **UNAFFECTED** |

**External Astra Prose Audit #1 does not grant scientific clearance.**

The causal oracle work and the numerical stress design are encouraging. The outstanding P0 demonstrates that the discrete clinical-prose component currently admits powerful non-semantic prediction. The additional P1 findings independently preclude clearance under the bank's stated governance contract.

A corrected, recommitted candidate requires a fresh independent clearance audit before unlocking development.