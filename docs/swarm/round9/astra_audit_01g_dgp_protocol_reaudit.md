# Astra Round 9 Audit #1g
## Milestone 1g Verification Audit

**Audit date** — 2026-12-25  
**Auditor** — Astra, independent external scientific and statistical auditor  
**Reference HEAD** — `f6421215abbd3c6510b3519de9b94210a2b91da3`  
**Candidate** — M1g working-tree artifacts, prior to the tracked lock commit  
**Gate 1g verdict — BLOCK**  
**Authorization — `[VETO: R9_DEV_UNLOCK]` REMAINS ACTIVE**

---

# 1. Executive Summary & Gate 1g Verdict

M1g delivers substantial, independently reproducible improvements. The redesigned numeric generator has a valid globally \(C^1\) canonical log-ratio wave, exact scalar/vector rounding parity, satisfactory population oracles, and substantially improved resistance to the original one-bit attacks. The revised interaction projector eliminates the catastrophic randomized-null behavior identified in Audit #1f.

The revised context-only S3 contract also resolves the original singleton-query contradiction at the specification level.

**Three P0 findings nevertheless remain unresolved.**

| Finding | Independent result |
|---|---|
| P0-D01 | Two explicitly prohibited two-visit, midpoint-symmetric statistics exceed the frozen \(r^2\le0.05\) threshold. The paired randomization implemented in the tests differs materially from the protocol. |
| P0-D02 | Newly demonstrated AST inspection paths still expose oracle data. The trusted fold-result exemption remains vulnerable to binding and container substitutions. |
| P0-D04 | In-memory authoritative replay certified manipulated diagnostics, configuration types and MIL provenance. Live preflight accepts a replacement generator carrying a canonical identifier. |

Several P1 mathematical and adjudication defects also survive.

### 1.1 Disposition totals

| Priority | Findings reviewed | Closed | Partial | Open without remediation |
|---|---:|---:|---:|---:|
| P0 | 4 | 1 | 3 | 0 |
| P1 | 4 | 0 | 4 | 0 |
| P2 | 4 | 1 | 3 | 0 |
| **Total** | **12** | **2** | **10** | **0** |

A **PARTIAL** finding remains unresolved at its assigned priority. The classification recognizes genuine remediation while preserving the outstanding release condition.

### 1.2 Execution integrity

- **Zero benchmark estimator fits** on retired suites, `adv_r9_dev`, or `adv_r9_sealed`.
- No repository files created, modified or deleted.
- No execution of a live sealed evaluation.
- Historical prediction verification used existing artifacts, read-only oracle reconstruction, and in-memory substitutions.
- Live-control regression checks used synthetic, nonbenchmark fixtures.
- All Python verification used the specified interpreter and restricted environment.
- Hugging Face resources were loaded locally with remote code disabled.
- The standalone realistic-prose work and separate long-document theory note were excluded from the core lock assessment.

The report contains aggregate and structural held-out diagnostics only.

### 1.3 Evidentiary limits

I independently recomputed fixed-statistic attacks, population quantities, mathematical identities, provenance commitments and artifact-integrity checks. I did not execute benchmark-trained Ridge, logistic, spline, GBDT or causal estimators.

Consequently, fitted-model performance claims in the manifest and honesty ledger receive no independent confirmation from this audit.

Future M2 implementation commitments receive credit as specifications where appropriate. They do not constitute executed verification.

---

# 2. Complete Remediation Disposition Matrix

## 2.1 Citation key

All line numbers refer to the audited working-tree versions.

| Key | File |
|---|---|
| B | `docs/swarm/round9/astra_audit_01f_dgp_protocol_reaudit.md` |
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
| S | `oci/swarm_pipeline/schema.py` |
| E | `scripts/swarm/eval_multimodal_mil_baseline.py` |
| F | `docs/swarm/round8/public/closing/probes.json` |

## 2.2 P0 findings

| Finding | Status | Independent verification |
|---|---|---|
| P0-D01 | **PARTIAL** | B:125–261. D:2015–2197,3181–3235. P:26–28,98–101. X:1196–1208,1226–1340,1381–1431. Exact rounding, smoothness and original additive attacks pass. Two permitted-family maxima are **0.05032319** and **0.05263186**. Protocol/test permutations disagree on all four draw-zero partitions examined. |
| P0-D02 | **PARTIAL** | B:264–365. A:340–449,817–850,1036–1152,1891–2008,2040–2077. All 27 production files pass. Original alias and serialization attacks blocked. Four additional executable oracle-access paths and multiple trusted-loop substitutions accepted. |
| P0-D04 | **PARTIAL** | B:407–547. L:484–526,777–835,1408–1438,1464–1526,1668–1699. Historical replay **48/48** succeeds. Fresh-control authentication improved. Multiple manipulated ACTIVE fixtures still certify. |
| P0-F01 | **CLOSED** | B:549–616. T:309–322. P:88,120,126. S3 opening now depends on context-only projections and positive selected alpha. No standalone query-range lower bound remains in the specification. Implementation verification remains scheduled under P:107,163. |

## 2.3 P1 findings

| Finding | Status | Independent verification |
|---|---|---|
| P1-D02 | **PARTIAL** | B:618–671. T:125–151. Original counterexample excluded. All 216 registered context and fold-complement checks passed ordinary transformations. A new admissible additive-shift example changes \(p_{\rm shared}\) from **2/2001 to 1**. |
| P1-D08 | **PARTIAL** | B:673–765. T:471–495. Original 128-row reversal fixture repaired, giving **6.97125567322** in both orientations. Ordering and whole-block policy substantially improved. Exact floating-point reversal and complete tie-breaking remain insufficiently specified. |
| P1-F01 | **PARTIAL** | B:767–833. T:477–495. Independent cubic null replay improves from **2,000/2,000** to **18/2,000** nominal passes and **0/2,000** maximum-budget passes. The degree-two linear projector is annihilated under the written lower-order projection. |
| P1-D09 | **PARTIAL** | B:835–928. T:231–233,275–279,309–357,408–420. Alpha cap repaired. Context and fold evidence substantially expanded. Contradictory fallback requirements, insufficient reconstruction evidence, exact S2 subtraction and absent golden vectors remain. |

## 2.4 P2 findings

| Finding | Status | Independent verification |
|---|---|---|
| P2-D01 | **CLOSED** | B:930–959. T:93–97. Correct sufficient condition and full signed curvature segment. **2,000** independent numerical inequality checks passed. |
| P2-F01 | **PARTIAL** | B:961–1002. D:2015–2197. M:84. P:27–28. Exhaustive scalar/vector **0 ULP** parity and global \(C^1\) proof pass. Some exact-zero and \(10^{-6}\) discretization wording remains too broad. |
| P2-F02 | **PARTIAL** | B:1004–1029. A:2982–3000,3054–3125,3262–3281. F:276–288,352–365. Both frozen digests verified. SD and fold-coupling wording corrected. T:223 retains a false zero-mean R-loss contrast claim. |
| P2-D03 | **PARTIAL** | B:1031–1071. H:56–88,164–170. Seven candidate commitments and two manifests agree. Three core files remain modified and six remain untracked, as expected before lock. The ledger contains unsupported pass claims and omits the updated W digest. |

---

# 3. Remaining and Newly Introduced Findings

## 3.1 P0-D01 — Numeric-note negative controls and paired ablation

**Status — PARTIAL**

**Evidence — D:2015–2197,2607–2630,3181–3235,3547–3613. X:963–1459. P:26–28,98–101. M:84. H:166.**

### A. Global smoothness and canonicalization

The redesigned wave is mathematically sound.

Write

\[
u(t)=
\begin{cases}
\dfrac{2\sin(2\pi t)-\sin(4\pi t)}{\sqrt{5/2}},
& |t|<1,\\
0,& |t|\ge1.
\end{cases}
\]

Its interior derivative is

\[
u'(t)=\frac{4\pi}{\sqrt{5/2}}
\left[\cos(2\pi t)-\cos(4\pi t)\right].
\]

Both \(u\) and \(u'\) vanish at the two endpoints. Therefore its extension by zero is globally \(C^1\).

For each conversion ratio \(R\) and display log-span \(L\), the implemented wave is

\[
\psi(z)=-u(z/L)
+u((z-\log R)/L)
+u((z+\log R)/L).
\]

The strict gap \(2L<\log R\) holds for all six analyte designs. The shifted supports are disjoint and the resulting function is odd.

| Check | Result |
|---|---:|
| Strict positive-gap designs | 6/6 |
| Branch boundary seams examined | 36 |
| Analytic value discontinuities | 0 |
| Analytic derivative discontinuities | 0 |
| Maximum local output excursion under seam perturbation | \(7.11\times10^{-15}\) |
| Exhaustive scalar/vector canonical rounding discrepancy | **0 ULP** |
| Attainable-grid parity failures | **0** |

I enumerated every attainable displayed grid value in both visit positions and both conversion branches, comparing the scalar rendering result with the vectorized canonicalization result at the float64 bit level.

This establishes the requested rounding repair.

The \(C^1\) conclusion applies to the canonical ratio wave itself. Subsequent clipping operations require separate smoothness qualifications.

### B. Continuous population identities

With independent fair unit signs, standardized log displays \(x_e,x_r\), and \(t=x_r-x_e\), the ideal wave reduces to

\[
\psi=-(s_es_r)u(t).
\]

For an additive single-visit signed statistic

\[
B=s_rb(x_r)-s_eb(x_e),
\]

averaging over the independent unused sign in each term proves

\[
E[B\psi]=0.
\]

The two-visit same-unit statistic is

\[
C=s_es_r\{b(x_r)-b(x_e)\}.
\]

For midpoint-symmetric \(b\), simultaneous reflection about the midpoint changes the sign of the odd wave while preserving the symmetric magnitude function. The corresponding integral vanishes.

The linear case also satisfies

\[
\int_{-1}^{1}t(1-|t|)u(t)\,dt=0.
\]

The ideal continuous identities are valid. They do not establish that every realized finite-sample diagnostic falls below a deterministic threshold.

### C. Independent context-only statistical replay

I reconstructed the Audit #1f generic measurement parser, removed recurrent distractors using context-note frequencies, discovered non-co-occurring token pairs without generator templates, assigned signs lexicographically, and froze centering and empirical midranks before examining query targets.

Exactly three pairs were recovered in every draw.

The following table reports maximum squared Pearson correlations over **108 comparisons per entry**. Each comparison uses one draw, one discovered pair and one of the three designated oracle targets.

| Magnitude function | Signed raw | Signed centered | Signed raw square | Signed centered square |
|---|---:|---:|---:|---:|
| Leading digit | .027657 | .036312 | .028326 | .019871 |
| Log decimal-stripped integer | .026718 | .026622 | .026897 | .038491 |
| Displayed value | .027667 | .031601 | .028641 | .040979 |
| Fractional log | .027135 | .026622 | .027684 | .038491 |
| Printed digit width | .026536 | 0 | .026536 | 0 |

All entries pass the frozen threshold.

The nonzero uncentered width statistic reduces to a pure unit-sign difference. Centered width and centered paired-unit character length contribute zero.

#### Rank attacks

For width \(w\), I used the Audit #1f middle-rank statistic

\[
b_w(p)=\mathbf 1\{|p-0.5|<w/2\}-w.
\]

| Statistic | Additive \(B\) maximum | Same-unit \(C\) maximum | \(C\) above .05 |
|---|---:|---:|---:|
| Middle 10% | .03907125 | **.05032319** | **1/108** |
| Middle 15% | .04669381 | .04418045 | 0/108 |
| Middle 20% | .03955828 | **.05263186** | **1/108** |
| Middle 25% | .04974971 | .04339070 | 0/108 |
| Empirical-rank cosine | .0209449 | .02447277 | 0/108 |
| Centered three-level folded rank | .02547347 | .02353563 | 0/108 |
| Continuous absolute folded rank | .0390605 | .02401481 | 0/108 |

The two failures are robust to the tested recurrence-counting conventions and strict versus inclusive midpoint boundaries.

The three-level definition is not sufficiently frozen in the reviewed documents. I used

\[
b(p)=\min(2,\lfloor6|p-0.5|\rfloor)-1.
\]

Removing the centering constant gives an additive maximum of **0.05236343**, with one exceedance. This sensitivity is another reason to freeze the precise transformation.

#### Same-unit linear and squared attacks

| Magnitude function | Linear \(C\) | Raw-square \(C\) | Centered-square \(C\) |
|---|---:|---:|---:|
| Leading digit | .037716 | .040417 | .032370 |
| Log decimal-stripped integer | .035693 | .035719 | .026729 |
| Displayed value | .035861 | .036223 | .027671 |
| Fractional log | .035693 | .035767 | .026729 |
| Width | 0 | 0 | 0 |

#### Individual leading-digit categories

All nine context-centered categories were evaluated separately.

| Category | Maximum \(r^2\) | Above .05 |
|---|---:|---:|
| 1 | .020028 | 0/108 |
| 2 | .024328 | 0/108 |
| 3 | .041017 | 0/108 |
| 4 | .017006 | 0/108 |
| 5 | .024429 | 0/108 |
| 6 | .040628 | 0/108 |
| 7 | .033169 | 0/108 |
| 8 | .024862 | 0/108 |
| 9 | .019187 | 0/108 |

**All 972 category comparisons pass.**

### D. Interpretation of the two failures

P:27 explicitly includes two-visit same-unit linear and midpoint-symmetric/even magnitude differences.

The two middle-rank indicators are members of that stated class.

H:166 claims no exceedances and a same-unit maximum near `.0387`. The broader frozen class does not reproduce that conclusion.

These are marginal finite-sample exceedances. They provide insufficient evidence, by themselves, of a large population shortcut. The continuous orthogonality argument remains credible.

They nevertheless violate the protocol's explicit all-comparisons requirement.

**The distinction matters for independent governance. A statistically plausible fluctuation cannot be silently reclassified as a passing deterministic test after the values are known.**

### E. Regression tests implement a materially different battery

**Evidence — X:1226–1340.**

| Test implementation | Defect |
|---|---|
| X:1226–1265 | Recurrence counting and context denominators differ from the stated note-frequency procedure. |
| X:1307–1313 | Zero-filled missing observations can enter centering and rank pools. |
| X:1321–1324 | The four named middle indicators actually cover 20%, 30%, 40% and 50%. |
| X:1321–1324 | The indicators omit the Audit #1f centering constant. |
| X:1326 | `tf_fold3` is continuous absolute rank distance, with no three-level discretization. |
| X:1327–1330 | Same-unit attacks omit raw displayed-value linear differences and the failing middle-rank indicators. |
| X:1332–1333 | Individual leading-digit indicators are uncentered. |

The existing regression assertions therefore cannot certify the complete P:27 battery.

### F. Conditional information removal and canonical recovery

All registered query rows were independently enumerated over all 64 unit assignments. All six measurements were jointly exchanged between visits for order symmetrization.

| Diagnostic | Propensity | Baseline arm | CATE |
|---|---:|---:|---:|
| Maximum unit-blind conditional variance fraction | \(1.15\times10^{-28}\) | .00065916 | .00065916 |
| Maximum visit-order-symmetrized variance fraction | \(6.54\times10^{-31}\) | .00276873 | .00276873 |
| Required maximum | .005 | .005 | .005 |

All pass.

Additional independent results were as follows.

| Diagnostic | Result |
|---|---:|
| Registered draws evaluated | 12/12 |
| Context and query partitions examined | 24/24 |
| Patient measurement span recovery | **100%** |
| Patient measurement parsing failures | **0** |
| Canonical query oracle reconstruction error | **0.0** |
| Full-note token-length maximum \(r^2\) | .0251505 |
| Token-length comparisons | 144 |
| Date-free lexical chronology accuracy | .4966046 |
| Maximum unsigned basic magnitude-change \(r^2\) | .0392737 |
| Pure sign-difference maximum \(r^2\) | .0265357 |
| Pure sign-product maximum \(r^2\) | .0387285 |

The parser verification checked the actual measurement spans and unit-aware extracted values, strengthening the count-only assertion at X:1073–1082.

The registered tests still require greater coverage. X:1196–1208 runs the enumeration for its initial draw, and X:1363–1367 uses a correlation criterion where the protocol also requires a conditional variance fraction.

### G. Paired randomization is not synchronized

**Evidence — P:98–101. X:1094–1098,1381–1431.**

The protocol freezes independent draw- and partition-indexed RNG streams, integer role order, visit separation, lexicographic unit ordering and stable patient ordering.

The test helper instead:

1. Uses seeds derived from the law stream.
2. Sorts textual role keys.
3. Applies its randomization to the initial draw.
4. Stops after the first matched occurrence.
5. Uses a separate digit-blind operation that replaces distractor digits.

I executed the test helper in memory and compared its result with an independent implementation of the prescribed permutation.

| Diagnostic | Result |
|---|---:|
| Independently reproduced protocol partitions | 24/24 |
| Mean fraction of measurement slots changed | .99339774 |
| Maximum randomized-oracle \(r^2\) | .0105257 |
| Draw-zero test/protocol partitions disagreeing | **4/4** |
| Fraction of slots differing between schedules | **98.75%–99.66%** |

The randomized control itself appears effective under the fixed-statistic oracle diagnostic. Its current regression implementation fails the claimed bit-identical agreement.

The mandatory fitted-estimator relative improvements remain unverified under this audit's execution restrictions.

### H. Fresh Monte Carlo verification

I generated an independent population sample of **250,000 rows per numeric law**, reconstructed the harmonics using an algebraically equivalent trigonometric expression, and independently calculated the population target moments.

Discrepancies below are expressed in outcome-scale units to preserve held-out confidentiality.

| Diagnostic | Development law | Held-out counterpart |
|---|---:|---:|
| Absolute normalized ATE discrepancy | .0012553 | .0030988 |
| Combined normalized MC SE | .0014095 | .0037200 |
| Absolute standardized discrepancy | .89057 | .83302 |
| Maximum independent conditional oracle difference | \(2.84\times10^{-14}\) | \(4.44\times10^{-16}\) |

The development law's exact analytic ATE is **+1.2000**, with **reference MC SE = 0.0**.

Exchangeability of the two visits and oddness of the component waves establish the development mean analytically.

### I. Information-theoretic scope

P:28 appropriately acknowledges that a sufficiently expressive learner can reconstruct the canonical input using the complete joint displayed tuple.

An independent joint odd-rank diagnostic attained a mean \(r^2\) of **.249536**, with all 108 comparisons above `.05`. A simpler joint directional diagnostic exceeded `.05` in **96/108** comparisons.

These observations fall outside the explicitly restricted additive and even-function battery. I do not classify them as additional formal violations.

They establish an important scientific interpretation limit. The paired controls demonstrate reliance on numeric information. They cannot independently establish that a predictor learned general physical-unit reasoning.

### Required corrections

1. Freeze every diagnostic mathematically, including centering, missing handling, recurrence denominator, rank ties and folded-rank discretization.
2. Resolve the two observed same-unit exceedances through an independently approved design or statistical acceptance rule.
3. Avoid selecting replacement seeds against observed held-out results.
4. Implement the complete 108-comparison battery for every prescribed family.
5. Replace the test randomization with the exact P:98–101 algorithm and require byte-identical results on all draws.
6. Restrict digit masking to patient measurement literals.
7. Align all test acceptance thresholds with P:27, including the weaker `.08` and `.06` thresholds at X:1084–1092,1222–1223.
8. Correct M:84 and H:166 after independent replay.

---

## 3.2 P0-D02 — Static benchmark perimeter remains bypassable

**Status — PARTIAL**

**Evidence — A:170–219,340–449,530,817–850,1036–1152,1346–1365,1891–2008,2040–2077. X:2022–2229. U:14192–14199.**

### A. Confirmed repairs

| Verification | Result |
|---|---:|
| Production pipeline files scanned | 27 |
| Production false positives | **0** |
| Active prohibited `np.empty` calls | 0 |
| Original lookup, serialization and state-access attacks blocked | 22/22 |
| Alternate metadata-container combinations blocked | 222/222 |
| Folded-string variants blocked | 4/4 |
| Law-ID case transformations blocked | 260/260 |

The revised linter recognizes the important Audit #1f alias, dynamic lookup, serialization and state-accessor cases.

The original nested definition, lambda, ordinary comprehension shadowing, generator shadowing, incorrect positional zip and unrelated helper cases were also blocked.

### B. Newly accepted oracle access

All four mechanisms below passed the actual `audit_estimator_source` implementation under in-memory source substitution. I separately verified that each recovered the same oracle array on a development truth object.

| Mechanism | Accepted expression or construction |
|---|---|
| Static reflection | `inspect.getattr_static(tr, "mu0_q")` |
| Member enumeration | `dict(inspect.getmembers(tr))["mu0_q"]` |
| Indirect state accessor | `operator.methodcaller("__getstate__")(tr)["mu0_q"]` |
| Shadowed allowlisted builtin | Locally bind `set = dict`, then evaluate `set(vars(tr))["mu0_q"]` |

The first three mechanisms also exposed protected metadata through alternative access paths. Eleven of the 37 protected metadata names were accepted through each tested route.

The helper perimeter also requires synchronization. Enumeration identified 65 private module-defined callables, with 64 covered by the tested protections. The newly introduced `_round_np` helper at D:2015 requires explicit review for registration.

### C. Trusted fold-result loop remains scope-confused

The real trusted loop at U:14192–14199 received in-memory source mutations.

| Mutation | Result |
|---|---|
| Nested function rebinding `fk` | Rejected |
| Lambda rebinding `fk` | Rejected |
| Ordinary list comprehension shadowing `fk` | Rejected |
| Generator shadowing `fk` | Rejected |
| Incorrect zip position | Rejected |
| Structural pattern capture rebinding `fk` | **Accepted** |
| Assignment expression escaping a comprehension into `fk` | **Accepted** |
| Replacement of a `fold_results` element before the loop | **Accepted** |
| Insertion into `fold_results` before the loop | **Accepted** |
| Local replacement of the `zip` callable | **Accepted** |

The linter is relying on insufficient evidence of the origin and continuing identity of the trusted object.

This is a static-enforcement defect. I found no evidence that the current production implementation actually receives benchmark truth objects.

### Required corrections

- Extend reflection and state-access recognition to the demonstrated accepted mechanisms.
- Resolve builtin identity lexically before granting any builtin-specific exemption.
- Include structural pattern bindings and escaping assignment expressions in scope analysis.
- Invalidate the trusted-loop exemption after mutations or unresolved aliases of its source container.
- Authenticate the actual producer and positional mapping of trusted results.
- Add all demonstrated cases as regression tests while retaining zero production false positives.
- Keep private helper and sensitive constant inventories synchronized with the generator.

For this narrow production exemption, a tightly frozen reviewed syntax pattern would be easier to audit than progressively broader inferred trust.

---

## 3.3 P0-D04 — Authoritative merger and live runner integrity

**Status — PARTIAL**

**Evidence — L:78–82,207–308,479–526,584–590,629–659,719–863,1049–1078,1118–1125,1178–1181,1312–1354,1408–1526,1570–1587,1668–1699. W:3163–3174. X:2408–2757. E:613–699. S:550–573.**

### A. Historical and synthetic replay methodology

I independently loaded the archived R5 shard records and prediction artifacts.

| Check | Result |
|---|---:|
| Original historical prediction artifacts verified | **48/48** |
| Historical oracle rescoring | Complete |
| Historical artifacts containing the new diagnostic payload | 0/48 |
| Raw historical artifacts accepted as ACTIVE with missing payload | 0 |
| In-memory augmented ACTIVE positive fixture | 48/48 |
| Synthetic live-control positive fixture | 3/3 |
| Incomplete 24-artifact fixture certified | No |
| Actual ACTIVE registry | Empty |

The ACTIVE historical fixture used the original predictions and oracle laws, with in-memory diagnostic overlays derived from retained records. Its control callback returned independent copies of archived canonical controls.

The separate synthetic fixture exercised the live-control callback without touching benchmark estimators.

These fixtures test certification behavior. They do not grant retrospective blind status to historical evaluations.

### B. Confirmed authentication repairs

| Mutation | Result |
|---|---|
| Missing `plan_version` | Rejected |
| Missing `n_draws` | Rejected |
| Missing `seed` | Rejected |
| Missing `mil_inner_folds` | Rejected |
| Boolean seed or draw index | Rejected |
| Unexpected estimator configuration field | Rejected |
| Altered non-null MIL fold count | Rejected |
| Pinned encoder substitution | Rejected |
| Caller manifest substitution | Rejected |
| Disabled oracle verification | Rejected |
| Disabled required controls | Rejected |
| Injected control delta fields | Rejected |
| Altered control `cate_r2` | Rejected |
| Record-only alpha mutation with unchanged diagnostic | Rejected |
| Altered null status, EIF SE, CATE or ranking score | Rejected |
| Control perturbation of \(5\times10^{-10}\) | Accepted with fresh canonical summary |

Recursive control key-set verification and publication from authenticated fresh controls substantially repair the Audit #1f summary-injection defect.

### C. Manipulations still receiving authoritative certification

The following mutations were accepted in complete in-memory replay.

| Mutation | Authoritative result |
|---|---|
| Empty diagnostic object plus altered record alpha | **True** |
| Coordinated alteration of record and saved alpha | **True** |
| Altered NPZ diagnostic MIL fold count | **True** |
| Null MIL fold count on a MIL record | **True** |
| Null record MIL weights digest | **True** |
| Null record MIL tokenizer digest | **True** |
| Boolean configuration value replaced by integer `1` | **True** |
| Integer context count represented as float | **True** |
| Flipped `neural_numeric_active` | **True** |
| `balance_max_smd` replaced by `999` | **True** |
| Fabricated MIL weight summary | **True** |

The null MIL count, boolean-to-integer configuration substitution and fabricated balance diagnostic also certified in the independent three-method synthetic fixture.

#### Root causes

**L:484–524** — The recursive comparison combines integer and floating-point values in one numeric branch. Strict integer identity is consequently absent for these fields.

**L:1414–1417** — Ordinary dictionary equality accepts Python's equality between boolean and integer representations.

**L:1422–1427** — A missing or null MIL fold count skips validation.

**L:1428–1438** — The artifact must contain a diagnostic object, but the five selected checks execute only when their respective keys are present.

**L:1464–1526** — The expanded deterministic scoring list is valuable. It still leaves several material diagnostics without independent verification.

**S:550–573** — The historical digest does not authenticate the complete expanded diagnostic payload.

A consistency comparison between two jointly editable values cannot establish their independent authenticity.

### D. Live preflight

The preflight experiment used synthetic provenance and replaced the estimator constructor with an immediate sentinel exception. No estimator was instantiated.

| Preflight condition | Result |
|---|---|
| Missing prediction output directory | Rejected before constructor |
| `include_text_controls=False` | Rejected before constructor |
| Boolean seed | Rejected before constructor |
| Contradictory live manifest | Rejected before constructor |
| Unknown law identifier | Rejected before constructor |
| Duplicate law identifier | Rejected before constructor |
| Correct canonical synthetic law | Reached sentinel |
| Replacement generator with canonical identifier and altered outcomes | **Reached sentinel** |
| String `"False"` supplied as controls flag | **Reached sentinel** |

L:812–825 verifies identifiers. L:833–835 subsequently samples the caller-supplied law object.

A synthetic law preserving its canonical identifier and truth tier, while shifting its generated context outcomes by a fixed amount, reached the constructor boundary.

The actual empty ACTIVE registry and retired-suite guards remain effective. I confirmed the tested retired CLI and API invocation paths rejected execution.

### Required corrections

1. Resolve actual generator objects exclusively from the authenticated canonical roster.
2. Require strict boolean identity for execution flags.
3. Enforce a mandatory live manifest reconstruction for active suites.
4. Require an exact, versioned diagnostic schema with mandatory keys, types, shapes and conditional nullability.
5. Compare configuration values recursively with strict type identity.
6. Require MIL fold counts and encoder evidence whenever the method activates MIL.
7. Authenticate the full inference-relevant diagnostic payload through the prediction commitment.
8. Independently reconstruct deterministic summaries from primary authenticated evidence.
9. Reject missing nullable fields where explicit presence is required.
10. Preserve historical replay as a separate nonblind pathway.

---

## 3.4 P0-F01 — Context-only opening contradiction resolved

**Status — CLOSED at the M1g specification level**

**Evidence — T:309–322. P:88,120,126.**

The revised S3 predicate is

\[
\begin{aligned}
\mathrm{opened}={}&
\neg\mathrm{abstained}
\land\neg\mathrm{withheld}\\
&\land\neg\mathrm{cate\_abstained}\\
&\land(0<\alpha\le1)\\
&\land\operatorname{ptp}
(\mu_{1,\mathrm{ctx}}-\mu_{0,\mathrm{ctx}})>0.
\end{aligned}
\]

No query-batch statistic enters this predicate.

A fixed context and rowwise prediction map can therefore produce identical predictions for a singleton, duplicated query, homogeneous query, subset, permutation and complete batch.

P:88 separates multirow benchmark slope adjudication from standalone validation.

This resolves the logical contradiction identified in B:549–616.

The present specification permits exact zero discrepancy across query batches. Demonstrating that the future estimator achieves it remains an M2 implementation obligation.

A separate numerical problem with the S2 predicate is addressed under P1-D09.

---

## 3.5 P1-D02 — Numerical invariance domain remains insufficient

**Status — PARTIAL**

**Evidence — T:125–151. B:618–671.**

### A. Original counterexample

The Audit #1f construction

\[
Y=A+10^{-8}Z,\qquad Y'=Y+10^9
\]

has a shift-to-within-arm-SD ratio approximately \(10^{17}\).

The revised limit of \(10^6\) correctly excludes it.

My independent reconstruction reproduced the original change from \(2/2001\) to \(1\) in the shared-alignment diagnostic.

### B. Registered-design checks

I reconstructed Gate I2 using the specified median imputation, canonical column order, SVD tolerance, two kernels, physical-arm ordering, 2,000 permutations and tie correction.

| Transformation | Disagreements over 216 checks |
|---|---:|
| Outcome scaling by \(10^{-16}\) | 0 |
| Column reversal with treatment reversal and affine outcome change | 0 |
| Additive outcome shift of \(10^5\) | 0 |
| Replacement of median imputation by zero imputation | 130 |
| Zero-imputation changes across the shared-alignment cutoff | 2 |

These checks affirm that the frozen preprocessing order has practical consequences.

### C. New counterexample inside the numerical ratio limit

Use 128 synthetic rows, repeating the four equally represented combinations

\[
(A,Z)\in\{0,1\}\times\{-1,1\}.
\]

Let every one of 128 covariate columns equal \(2A-1+Z\).

Set \(B=(Z+1)/2\), and let \(W\) indicate the second half of the row sequence.

Define

\[
Y=2^{53}+2+2B+8A+4W,\qquad Y'=Y+1.
\]

| Quantity | Original | Shifted |
|---|---:|---:|
| Within-arm SD | \(\sqrt5\) | 2 |
| Distinct outcome levels | 8 | 4 |
| \(p_{\rm treat}\) | 2/2001 | 2/2001 |
| \(p_{\rm shared}\) | **2/2001** | **1** |

The shift ratio is

\[
\frac{1}{\sqrt5}\approx0.4472,
\]

well inside the stated limit.

The pre-existing location of the outcome makes adding one unit susceptible to float64 rounding. Both versions retain substantial within-arm variation.

If “preserving representability” is intended as an additional independent restriction, the numerical inequality fails to characterize that restriction.

I also reproduced norm-underflow failure using representable small outcomes and an allowed multiplicative rescaling. Squared-norm arithmetic can erase variation even when the scaled observations remain finite and nonzero.

### Required corrections

- Bound the original and transformed outcome location relative to within-arm variation.
- Specify a quantitative floating-point preservation condition using actual representable spacing.
- Use scaled sum-of-squares or equivalent stable norms.
- Include explicit overflow, underflow, rank and decision-margin qualifications.
- Add both synthetic counterexamples to the mathematical regression suite.

---

## 3.6 P1-D08 — Treatment reversal and deterministic block selection

**Status — PARTIAL**

**Evidence — T:471–495. R:1342–1359. B:673–765.**

### A. Raw residual repair

The revised direction is

\[
r_c=(A-\hat e)-\overline{(A-\hat e)},\qquad
r_u=r_c/\|r_c\|_2.
\]

Under mathematical treatment reversal,

\[
(1-A)-(1-\hat e)=-(A-\hat e).
\]

Both screening directions therefore change sign, and their squared projection scores are invariant in exact arithmetic.

The explicit zero-residual guard resolves the undefined normalization case.

| 128-row fixture | Original orientation | Reversed orientation |
|---|---:|---:|
| Previous mixed-scale score | 10.115662 | 4.822448 |
| Revised raw-residual score | **6.97125567322** | **6.97125567322** |
| Treatment-only score | 0 | 0 |

The original material reversal defect is repaired.

### B. Rotation, budget and whole-block policy

| Check | Result |
|---|---:|
| Symmetric-square residual effective rank | 1 |
| Original interaction \(Q\) | 32 |
| Rotated interaction \(Q\) | 32 |
| Maximum projector discrepancy | \(5.9\times10^{-17}\) |
| Five-pool untied raw budget before reduction | 2,250 |
| Selected feasible raw budget | 1,120 |
| Correct one-degree-of-freedom critical value | 19.72795436 |

T:495 explicitly admits the strongest passing block whole, permits its effective rank to exceed eight, and continues scanning after later oversized candidates.

That resolves the original whole-block ambiguity.

### C. Remaining numerical exactness problem

T:473 claims exact zero treatment-swap discrepancy. Float64 subtraction and threshold comparison do not support this unconditional claim.

I constructed a balanced 128-row factorial design with independent binary signs \(x,y,z\), treatment \(A=(x+1)/2\), and tested column \(g=xyz\).

Using

\[
\hat e=A-0.1x(1+0.23381381305324375\,yz)
\]

keeps all propensity values strictly inside the unit interval.

| Quantity | Value |
|---|---:|
| Original \(Q\) | 6.634896601021210 |
| Reversed \(Q\) | 6.634896601021223 |
| Nominal critical value | 6.634896601021217 |
| Screening decision | **Changes** |

This is a deliberately constructed floating-point boundary case. Its practical prevalence is unestablished.

It disproves the unconditional bit-exact screening guarantee. Similar behavior occurs near the residual-direction eligibility threshold.

The canonical tie key also needs to encode the repeated-pool orientation for Type 2a candidates. A sorted pool-ID set alone does not distinguish which pool is repeated when corresponding block ranks coincide.

### Required corrections

1. Define a symmetric floating-point construction or deterministic critical-value tolerance.
2. Qualify exact arithmetic separately from numerical decision stability.
3. Freeze an injective candidate tie key including repeated-pool identity.
4. Specify the intentional difference between the new scaled residual guard and R:1357's absolute guard.

---

## 3.7 P1-F01 — Cross-fitting repairs the major null failure, with remaining projector defects

**Status — PARTIAL**

**Evidence — B:767–833. T:477–495.**

### A. Independent reproduction of Audit #1f

I used the prescribed synthetic design with `default_rng(1901)`, \(n=256\), \(d=25\), a centered Gaussian QR basis scaled by \(\sqrt n\), a balanced alternating second-pool column, and 2,000 balanced treatment permutations.

For the repeated-pool quadratic-form fallback, the equivalent Gram representation is

\[
K=(BB^\top)^{\circ2}\odot zz^\top.
\]

The lower-order matrix is

\[
H=[1,z,\|b\|^2,\|b\|^2z].
\]

| Old adaptive projector | Independent result |
|---|---:|
| Minimum null \(Q\) | 109.428844 |
| Median null \(Q\) | 133.776981 |
| Maximum null \(Q\) | 157.478399 |
| Nominal passes | 2,000/2,000 |
| Maximum-budget passes | 2,000/2,000 |

This reproduces Audit #1f's catastrophic selection behavior.

### B. Revised two-fold projector

I used the frozen independent half-partition construction, centered and normalized each training-half direction, normalized the fitted tensor, evaluated exclusively on the opposite half, residualized against the held-out lower-order span, and aggregated the two signed scores.

| Projector | Median \(Q\) | Nominal passes | Maximum-budget passes |
|---|---:|---:|---:|
| Cubic quadratic form | .442746 | 18/2,000 | **0/2,000** |
| Degree-two bilinear | .417016 | 12/2,000 | **0/2,000** |
| Degree-two linear, intercept-only residualization | .504650 | 16/2,000 | **0/2,000** |
| Degree-two linear, literal full lower-order residualization | 0 | 0/2,000 | 0/2,000 |

The cubic maximum was **11.67047**, below the maximum-budget critical value of approximately **19.859825**.

The maximum observed cubic rotation discrepancy was \(2.84\times10^{-14}\). Treatment reversal produced zero discrepancy in this replay.

Additional cubic sensitivity checks at dimensions 7, 21 and 40 produced 10, 22 and 24 nominal passes respectively, with zero maximum-budget passes in each 2,000-trial experiment.

The null improvement is substantial and independently supported.

The precise median and counts at T:493 were not reproduced. The discrepancy requires a fully specified executable reference fixture.

### C. Degree-two linear projection is annihilated

T:480 introduces a signed linear projector. T:481 directs orthogonalization against a lower-order span containing the corresponding raw block.

For any fitted vector \(w\),

\[
q=B_aw\in\operatorname{col}(B_a).
\]

If

\[
H=[1,B_a,B_b],
\]

then

\[
(I-HH^+)q=0.
\]

This holds separately on either evaluation half.

The largest numerical residual norm in the 2,000-trial experiment was approximately \(6.95\times10^{-14}\), below the written zero-direction guard.

Consequently, the literal linear projector cannot produce the nonzero screening results advertised in T:493.

### D. Remaining statistical qualifications

T:491 checks the norm of the held-out direction before using a correlation. A constant but nonzero held-out direction can pass that guard while having zero centered variance.

T:493 also states

\[
\operatorname{Var}(z_{\rm cf})
=\frac{1+\operatorname{Corr}(z_0,z_1)}2\le1.
\]

This equality assumes unit marginal variances.

In general,

\[
\operatorname{Var}(z_{\rm cf})
=\frac{\operatorname{Var}(z_0)+\operatorname{Var}(z_1)
+2\operatorname{Cov}(z_0,z_1)}4.
\]

Even the simple finite-population permutation correlation has a non-unit finite-sample variance under the stated \(\sqrt m\) scaling.

Furthermore, selecting the larger of treatment and propensity-residual screening statistics introduces additional selection. If propensity estimates are constructed using the complete outer training sample, their dependence on the held-out internal half also requires qualification.

The heuristic designation at T:493 is appropriate. Claims of complete removal of all adaptive bias are stronger than the demonstrated result.

### Required corrections

- Freeze explicit degree-two linear and bilinear projector equations.
- Specify a separate lower-order span for each projector.
- Add a centered-variance guard for held-out directions.
- Specify behavior when only one half has usable variance.
- Correct the variance identity and qualify residual-direction dependence.
- Freeze an executable deterministic null fixture that reproduces the published results.
- Retain both rotation and treatment-swap sensitivity tests.

---

## 3.8 P1-D09 — Independent scoring adjudication remains incomplete

**Status — PARTIAL**

**Evidence — T:231–233,249–279,309–357,408–420. P:88,98–107,126,163. U:8486–8535,13711–13735. E:1577–1580.**

### A. Alpha-grid repair

The revised grid is

\[
(0,\ .10,\ .15,\ .22,\ .32,\ .48,\ .70,\ 1.00).
\]

| Property | Result |
|---|---:|
| Largest alpha | 1.00 |
| Largest adjacent positive ratio | 1.50 |
| Largest midpoint relative discrepancy | 20% |
| Compatibility with existing E:1577–1580 | Pass |

The previously identified upper-limit conflict is resolved.

The existing validator permits a null alpha under some historical conditions. The future R9 validator must enforce T:309's stricter non-null contract.

### B. Exact S2 context subtraction can reject a legitimate projection

T:315 requires

\[
\operatorname{ptp}(\mu_{1,\rm ctx}-\mu_{0,\rm ctx})=0
\]

exactly for S2.

U:8486–8535 constructs a constant-contrast solution by adding a fixed gap to a heterogeneous prognostic baseline and separately returning a constant CATE array.

I executed the existing projection helper on synthetic input with baseline values `[.1, .2, .6, .7]`, a constant additive contrast and compatible target moments.

| Quantity | Result |
|---|---:|
| Emitted CATE range | **0.0** |
| Range recomputed from arm subtraction | **\(2.77556\times10^{-17}\)** |
| Mean coherence error | Approximately \(10^{-17}\) |

The result satisfies P:126's numerical coherence requirement, while violating T:315's literal S2 context requirement.

**Required fix:** Preserve exact constancy of the emitted closed CATE vector and enforce arm-difference coherence using the frozen numerical tolerance.

### C. Canonical folds require a fully specified effective seed

T:327,416 require equality with the registered `_swap_symmetric_folds` construction.

U:13711–13735 determines an effective fold count and calls the splitter using a seed offset.

The current theory does not resolve whether its `seed` refers to the public estimator seed or that effective splitter seed.

On a synthetic alternating 128-row assignment with five folds, the unshifted and shifted constructions disagreed on **101/128 fold IDs**.

Precise fold-count clipping, index order and effective seed must be frozen.

### D. Fallback conditions remain contradictory

T:277–279 requires tier-one fallback on any abstained bounded study with unsupported mass and a collapsed interval.

T:334 permits `crossover_fallback=True` only in Regime C.

T:335 sends a failed Regime B interval to terminal fallback.

For Regime B with unsupported mass and collapsed raw width, these requirements imply incompatible crossover flags.

A second contradiction occurs between T:326 and T:330–334.

- T:326 requires every emitted ATE bound pair to be ordered.
- T:332 explicitly recognizes negative pre-fallback width as a trigger.
- T:330 requires the raw pre-fallback pair to be emitted.

An inverted raw interval such as `[.4, .3]` must be recorded to diagnose the trigger, while violating the universal ordering requirement.

### E. Fallback reconstruction remains underidentified

The expanded mask, fold and endpoint payload is a significant improvement.

However, the following consistency checks cannot independently establish the provenance of their inputs:

- The claim that an arm was demoted implies zero supported rows. The reverse implication and underlying eligibility evidence are absent.
- Raw endpoints can be edited consistently with their corresponding trigger flags.
- The raw ATE endpoint need not be reconstructed from authenticated pre-clamping score contributions.
- The reported tier-one bound can be independently fabricated when the underlying unsupported-arm contributions are unavailable.

Authentication of a submitted interval and Boolean trigger proves consistency only with the submitted evidence.

### F. Digest v2

T:339–356 materially improves the serialization specification through explicit type tags, length prefixes, canonical floating-point values, fixed-key mappings and a six-section schema.

I found no intrinsic prefix ambiguity in the stated primitive encodings when applied to a fixed, validated schema.

Remaining obligations include:

1. Explicit conversion of list-valued projected arms into canonical float64 arrays.
2. Explicit array traversal order and mask encoding precedence.
3. Rejection of invalid types and unexpected fields before normalization.
4. Preservation of every adjudication-relevant diagnostic field.
5. Independent, byte-exact golden fixtures and mutation tests.

T:357 and P:163 explicitly defer four golden test vectors to M2. No independently verifiable set of four expected byte payloads and SHA-256 results is currently supplied.

The existing S:550–573 digest cannot demonstrate v2 compatibility.

**Golden-vector verification remains outstanding.** This is a disclosed implementation dependency, alongside the independently identified contract defects.

### Required corrections

- Harmonize S2 subtraction and arm-coherence requirements.
- Freeze effective fold parameters and construction.
- Reconcile T:277–279 with T:334–336.
- Separate raw diagnostic endpoint admissibility from released interval validity.
- Authenticate sufficient pre-clamping score and support evidence.
- Freeze the four golden digest fixtures and joint-inconsistency mutations before authoritative R9 adjudication.

---

## 3.9 P2-D01 — Stage-B convergence correction verified

**Status — CLOSED**

**Evidence — T:93–97.**

Let \(m(\lambda)\) denote the mean logistic projection function.

The targeting equation and mean-value theorem give

\[
|\lambda|
\le
\frac{|D_n+\Delta_{\rm clip}|}{c_0},
\]

provided the derivative is bounded below by \(c_0>0\) throughout

\[
[\min(0,\lambda),\max(0,\lambda)].
\]

Therefore

\[
|\lambda|
\le
c_0^{-1}|D_n|
+c_0^{-1}|\Delta_{\rm clip}|.
\]

The two separate \(O_p(n^{-1/2})\) conditions are sufficient. Cancellation permits convergence without both separate conditions.

The revised text correctly recognizes this distinction.

All 2,000 independent numerical inequality checks passed, including negative shifts.

---

## 3.10 P2-F01 — Remaining precision and exact-zero wording

**Status — PARTIAL**

**Evidence — D:2127–2141,2179. M:84. P:27–28.**

The rounding and seam defects are repaired.

I independently integrated the rounded-grid distribution using exact log-bin probabilities with clipped endpoint bins.

| Diagnostic | Maximum absolute discrepancy |
|---|---:|
| Rounded-grid weighted linear wave moment | \(3.10516\times10^{-7}\) |
| Correlation with displayed raw two-visit difference | \(2.76267\times10^{-6}\) |
| Actual wave versus ideal signed displayed-wave identity | \(1.61876\times10^{-6}\) |

The last two quantities demonstrate why a blanket \(10^{-6}\) guarantee requires a precisely specified metric.

P:28's broader \(10^{-4}\) qualification is compatible with these observations.

The nonzero conditional variance fractions reported in §3.1 also require clearer separation between the ideal odd component wave and the final causal target functions.

Exact cancellation of one component does not automatically imply exact cancellation after nonlinear transformations.

**Required corrections**

- Define the precise moment, norm or correlation to which each numerical tolerance applies.
- Reserve exact population equality for the proved ideal continuous identities.
- Replace unconditional zero-information wording for the final targets with the validated conditional variance limits.
- Synchronize D:2133–2141, M:84 and P:28.

---

## 3.11 P2-F02 — Probe provenance verified, residual mathematical wording incorrect

**Status — PARTIAL**

**Evidence — A:2982–3000,3054–3125,3262–3281,3374–3397. F:276–288,352–365. X:2234–2405. T:156–161,223–228.**

### A. Probe 6 provenance

The independently calculated raw artifact SHA-256 is

```text
45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f
```

The independently reconstructed frozen Probe 6 baseline digest is

```text
8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963
```

Both match the new commitments.

| Check | Result |
|---|---:|
| Archived probe entries reconciled | 35/35 |
| Probe 6 reference rows reconciled | 5/5 |
| CPU configuration | Verified |
| Single-worker configuration | Verified |
| Fabricated self-digested references rejected | 4/4 |
| Clean no-X4 reference ratio | .5587112131 |
| Frozen clean requirement | .54 |
| No-X4 reference passes | No |
| NaN and monotonicity callbacks | Pass |

These checks support continued closure of the previously resolved P0-D03.

### B. Corrected mathematical wording

T:156–161 now correctly distinguishes the full-cohort population SD convention from the revised retention filter.

\[
\operatorname{SD}(A)=\sqrt{p(1-p)}
\]

gives `.5` under balance and approximately `.433013` at treatment prevalence `.25`.

T:227 correctly gives neighboring same-arm probability

\[
p^2+(1-p)^2,
\]

including `.5` and `.68` in its two illustrations.

### C. False zero-mean R-loss contrast

T:223 states that the excess contrast

\[
\Delta L_R=L_R(0)-L_R(\alpha)
\]

has zero mean under a constant treatment-effect null.

Take exact nuisances, constant true effect \(\tau_0\), and an independently constructed candidate deviation \(g(X)\).

Then

\[
E[L_R(0)-L_R(g)]
=
-E[e(X)(1-e(X))g(X)^2].
\]

For \(e=0.5\) and any candidate with \(g^2=1\), the expected contrast is **−0.25**.

It vanishes only under additional conditions, including a zero candidate deviation or an explicit correction for the quadratic penalty.

**Required fix:** State the correct negative expected excess under the null, or define and derive a genuinely centered score.

---

## 3.12 P2-D03 — Commitments and governance synchronization

**Status — PARTIAL**

**Evidence — H:56–88,164–170. M:22–28.**

| Commitment | Independent result |
|---|---|
| Candidate generator source | Match |
| Anti-cheating source | Match |
| Evaluation runner source | Match |
| DGP regression tests | Match |
| DGP manifest document | Match |
| Protocol | Match |
| Theory notes | Match |
| Development manifest | Match |
| Held-out manifest | Match |
| Retired generator commitments | 9/9 match |

The updated `tests/test_unified_v35.py` SHA-256 is

```text
8dfa46184a8b658ad56e50f27e8a036a741765054281ef46b2f497e162299248
```

It is absent from H:63–70's auxiliary commitment inventory.

The core candidate currently consists of three modified tracked files and six untracked files. This is consistent with the stated pre-lock workflow.

The outstanding lock commit is expected at this stage. It is not the reason for the scientific veto.

H:166–169 nevertheless records materially stronger closure conclusions than the independent evidence supports.

### Required corrections

- Add the updated W commitment.
- Correct the numeric, linter, runner and mathematical closure entries.
- Record the actual independently verified null experiment and unresolved discrepancies.
- Regenerate affected commitments after remediation.
- Complete a clean tracked core lock following successful independent re-audit.
- Continue excluding the separately developed prose-bank artifacts from this lock.

---

# 4. Independent Verification Matrix

## 4.1 Entire 52-law benchmark suite

**Evidence — D:1281–1296,3351–3380,3443–3821,3829–3905. X:371–448,1531–1641,1947–2021.**

| Verification | Independent result | Assessment |
|---|---:|---|
| Registered laws | 52 | Pass |
| Distinct law identifiers | 52 | Pass |
| Distinct checked law RNG roots | 52 | Pass |
| Registered draws reconstructed | 312/312 | Pass |
| Unique study identifiers | 312/312 | Pass |
| Assignment replay agreement | 312/312 | Pass |
| Context treatment-effect identities | 312/312 | Pass |
| Query arm/CATE identities | 312/312 | Pass |
| Query ATE arithmetic | 312/312 | Pass |
| Registered tier consistency | 312/312 | Pass |
| Coupled factual treatment reversal | 312/312 | Pass |
| Singleton query-prefix checks | 52/52 | Pass |
| Observed metadata fields inventoried | 34 | Pass for inventory |
| ATE-feasible laws | 42 | Reconciled |
| Powered CATE laws | 22 | Reconciled |
| Null or underpowered feasible laws | 20 | Reconciled |
| Minimum matched non-tiny controls | 2 | Pass |

I identified no new population-law assignment, factual reversal, query-prefix or target-arithmetic defect in these checks.

## 4.2 Population oracle verification

**Evidence — D:1361–1392,1938–2197,2396–2719. X:1481–1641,1834–1946.**

| Verification | Result |
|---|---:|
| Exact discrete census laws | 38 |
| Discrete support cells independently aggregated | 2,180 |
| Nonpositive census masses | 0 |
| Maximum census normalization/reference arithmetic discrepancy | \(7.11\times10^{-15}\) |
| Exact census regression cases passed | 38/38 |
| Wide-panel regression cases passed | 12/12 |
| Capture-shift cases passed | 2/2 |
| Independent continuous-reference laws | 14 |
| Fresh MC rows per law | 250,000 |
| Maximum normalized ATE discrepancy | .003099 |
| Maximum absolute standardized ATE discrepancy | .891 |
| Maximum normalized CATE SD discrepancy | .002319 |
| Maximum relative outcome-scale discrepancy | .002504 |
| Maximum relative EIF SE discrepancy | .001057 |
| Manual marginal TV designs inspected | 42 |
| Maximum analytic marginal TV | \(1.996\times10^{-7}\) |
| Required TV ceiling | \(2\times10^{-5}\) |

The discrete recalculations included arm moments, population treatment effects, CATE heterogeneity, randomized outcome scale, naive bias, overlap and EIF quantities.

For the wide-panel Monte Carlo verification, I independently constructed population covariates and integrated the generator's conditional law evaluator. The numeric-law conditional equations received the additional independent harmonic reconstruction described in §3.1.

## 4.3 RMST, support and structural checks

**Evidence — D:1361–1392,2396–2719. X:1531–1870. T:463–467.**

| Verification | Independent result |
|---|---:|
| RMST census-arm moment reconstructions | 752 |
| Maximum survival-moment and bound discrepancy | \(3.16\times10^{-16}\) |
| Maximum reversed-interval discrepancy | \(3.02\times10^{-16}\) |
| Missing-arm schedule lower-bound assertions | Pass |
| Coupled factual reversal fixtures | Pass |
| Structural support and interval containment checks | Pass |
| F4 zero-marginal interaction checks | Pass |
| F5 full-context stress failures | 0/20 |
| F5 fold-complement stress failures | 0/20,000 |
| Additional RMST stress seeds | 200 |
| Independent discrete DR-RMST remainder identities | 2,000 |
| Maximum DR-RMST algebraic discrepancy | \(2.07\times10^{-14}\) |

The separately checked discrete remainder supports the distinction between treatment-propensity correctness and censoring-nuisance correctness made in T:229,463–467.

The population bounds passed the evaluated checks. The outstanding P1-D09 concerns the future estimator's fallback evidence and adjudication.

## 4.4 Numeric-note verification summary

| Verification | Result | Assessment |
|---|---:|---|
| Global real-valued wave smoothness | 36/36 seams | Pass |
| Strict positive branch gap | 6/6 | Pass |
| Exhaustive canonical rounding parity | 0 ULP | Pass |
| Registered patient measurement parsing | 100% | Pass |
| Canonical query oracle recovery | 0 error | Pass |
| Unit-blind conditional variance fraction | .00065916 maximum | Pass |
| Order-symmetrized variance fraction | .00276873 maximum | Pass |
| Original centered linear and square attacks | 0 exceedances | Pass |
| Centered middle-rank additive attacks | 0 exceedances | Pass |
| Individual centered leading-digit categories | 0/972 exceedances | Pass |
| Two-visit middle-rank attacks | **2 exceedances** | **Fail** |
| Exact paired test/protocol agreement | **0/4 partitions** | **Fail** |
| Independent protocol permutation reproducibility | 24/24 | Pass |
| Token-length fixed statistics | .0251505 maximum | Pass |
| Development analytic ATE | +1.2000 | Pass |
| Development reference MC SE | 0.0 | Pass |
| Fresh numeric population MC verification | Both within one combined SE | Pass |
| Benchmark-trained ablation performance | Unexecuted | Restricted |

## 4.5 Tokenizers, text, encounter controls and confidentiality

**Evidence — X:137–220,449–717,758–962. P:25–29.**

| Verification | Independent result |
|---|---:|
| Local tokenizer configurations | 50/50 |
| Distinct primary tokenizer digests | 35 |
| Slot and filler-order parity comparisons | 168,000 |
| Parity mismatches | 0 |
| Frozen semantic prototype checks | Pass |
| Minimum checked prototype diagnostics | .97222 / .91667 / .900069 |
| Rendered notes inspected for lexical separation | 329,690 |
| Cross-split four-gram collisions | 0 |
| Prior numeric-bank four-gram collisions | 0 |
| Prior clinical-code source inventories inspected | 28 |
| Normalized prior code collisions | 0 |
| Exclusive inventory document matches | 0/108 |
| Encounter companion shortcut errors | 0 |
| Chronology AUROC range | .48453–.50253 |
| Setting-count AUROC range | .47580–.54199 |
| Availability AUROC range | .47038–.50007 |

The lexical checks covered generated material and the in-scope publication documents. They provide evidence against the tested disclosure mechanisms, without establishing that arbitrary semantic information extraction is impossible.

## 4.6 Mathematical screening and targeting

| Verification | Result | Assessment |
|---|---:|---|
| Stage-B sufficient-condition checks | 2,000/2,000 | Pass |
| Registered Gate I2 ordinary transformation checks | 216/216 | Pass |
| Original extreme-shift exclusion | Correct | Pass |
| New large-offset additive shift | Decision changes | Fail |
| Original treatment-reversal fixture | 6.97125567 both | Pass |
| Exact numerical reversal at constructed cutoff | Decision changes | Fail |
| Symmetric-square rotation | \(5.9\times10^{-17}\) | Pass |
| Raw component budget | 1,120 | Pass |
| Original cubic adaptive nominal null | 2,000/2,000 | Reproduced |
| Revised cubic nominal null | 18/2,000 | Substantial improvement |
| Revised cubic maximum-budget null | 0/2,000 | Pass |
| Revised cubic rotation discrepancy | \(2.84\times10^{-14}\) | Numerically satisfactory |
| Literal degree-two linear residualization | All zero | Fail |
| Alpha upper bound | 1.00 | Pass |
| Alpha largest adjacent ratio | 1.50 | Pass |
| Exact S2 arm subtraction | \(2.78\times10^{-17}\) range | Fail literal contract |
| Canonical seed ambiguity fixture | 101/128 differing IDs | Fail |
| Four frozen digest vectors | 0 supplied | Outstanding |

## 4.7 Anti-cheating, public probes and evaluation integrity

| Verification | Result | Assessment |
|---|---:|---|
| Production AST false positives | 0/27 | Pass |
| Original reflection and state-access attacks | 22/22 rejected | Pass |
| Metadata-container attack combinations | 222/222 rejected | Pass |
| Law identifier case variations | 260/260 rejected | Pass |
| Newly demonstrated executable oracle accesses | 4 accepted | Fail |
| Newly demonstrated trusted-loop substitutions | 5 accepted | Fail |
| Raw public probe artifact digest | Match | Pass |
| Frozen Probe 6 digest | Match | Pass |
| Immutable reference substitution tests | 4/4 rejected | Pass |
| Historical prediction replay | 48/48 | Pass |
| In-memory ACTIVE positive replay | 48/48 | Pass |
| Separate synthetic live-control fixture | 3/3 | Pass |
| Missing mandatory plan headers | 4/4 rejected | Pass |
| Control delta and CATE manipulation | Rejected | Pass |
| Manipulated diagnostics and configuration | Multiple certifications | Fail |
| Caller-supplied replacement generator | Reached constructor boundary | Fail |
| Live estimator fits | 0 | Compliant |
| Actual ACTIVE registry | Empty | Pass |

---

# 5. Final Disposition

## 5.1 Gate 1g decision

| Release condition | Disposition |
|---|---|
| Zero unresolved P0 findings | **NO — 3 remain** |
| Zero unresolved P1 findings | **NO — 4 remain** |
| Population DGP oracle verification | Pass within stated verification limits |
| Numeric-note frozen shortcut battery | Fail |
| Canonical rounding and smoothness | Pass |
| Context-only S3 specification | Pass |
| Static benchmark perimeter | Fail |
| Authoritative merger and live preflight | Fail |
| Mathematical screening specification | Partial |
| Independent scoring adjudication | Partial |
| Probe 6 provenance | Pass |
| Clean tracked M1g lock | Pending |
| Authorization to evaluate `adv_r9_dev` | **WITHHELD** |

## 5.2 Required remediation before reconsideration

The next candidate must, at minimum:

1. Resolve the two numeric same-unit threshold failures and freeze the complete negative-control battery.
2. Synchronize the digit-blind and paired value-randomized controls with P:98–101.
3. Close the demonstrated reflective, container and trusted-loop AST bypasses.
4. Reject incomplete, mistyped, jointly manipulated and unauthenticated diagnostic evidence.
5. Ensure that live evaluation samples only registered canonical generator objects.
6. Repair the numerical invariance and screening-boundary specifications.
7. Resolve the degree-two projector contradiction and freeze reproducible null fixtures.
8. Reconcile fallback equations, effective fold parameters and S2 arm arithmetic.
9. Correct the remaining mathematical and ledger overclaims.
10. Complete independent re-audit before recording final M1g authorization.

The four golden prediction-digest fixtures and executable adjudicator must also be completed at their declared implementation milestone before any evaluation whose authorization depends on them.

## 5.3 Authorization

The current candidate has demonstrated meaningful scientific improvements, including a valid smooth numeric wave, strong oracle agreement and an effective repair of the major adaptive-selection defect.

The outstanding failures concern enforceable benchmark commitments, oracle isolation, authoritative certification and reproducible mathematical adjudication.

**A clean tracked commit of the audited candidate would remain insufficient to authorize development-split evaluation.**

**`[VETO: R9_DEV_UNLOCK]` REMAINS ACTIVE.**

**`adv_r9_dev` remains locked. `adv_r9_sealed` remains sealed.**

**Final Gate 1g verdict — BLOCK.**