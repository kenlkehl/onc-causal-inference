# Astra — Round 9 Audit #1
## Milestone 1 · Mathematical Protocol & Adversarial Healthcare DGP Suite

**Gate 1 verdict — BLOCK**

**Authorization to unlock `adv_r9_dev` is withheld.** The sealed suite must remain locked.

| Audit attribute | Result |
|---|---|
| Baseline HEAD | `f6421215abbd3c6510b3519de9b94210a2b91da3` |
| Generator SHA-256 prefix | `661db027d9d8` |
| Anti-cheating SHA-256 prefix | `458a1fddb4cf` |
| Laws inspected | 44 |
| Generator draws inspected | 264 |
| Context / query patients inspected | 210,384 / 62,656 |
| Estimator fits performed | **0** |
| Repository files modified, created or deleted | **0** |
| Open findings | **12 P0, 12 P1, 6 P2** |

All Python verification used the requested interpreter and environment restrictions. Tokenizer inspection was offline, with remote code disabled. I did not execute estimator-fitting tests, benchmark runners or sealed evaluations.

Sealed results below are aggregate diagnostics. Exact sealed seeds, lexical content, clinical codebooks and numerical mechanism coefficients are intentionally withheld.

---

# 1. Executive summary

The generator has a substantial, generally correct mathematical foundation. Independent enumeration reproduced the discrete population moments, crossing-hazards RMST calculations, observable-chart Bayesian marginalization, and original-orientation sharp bounds to numerical precision. Independent large-sample wide-panel simulations also supported the reference moments.

However, the proposed lock fails several mandatory scientific-integrity conditions.

| Area | Assessment |
|---|---|
| Original-orientation population oracle arithmetic | **PASS** |
| Observable-chart conditioning and capture-shift marginalization | **PASS**, subject to estimand clarification |
| Sharp-bound treatment-swap symmetry | **FAIL** |
| Clinical text and numeric surface parity | **FAIL** |
| Encounter and manual-feature shortcut resistance | **FAIL** |
| Strict cross-suite separation | **FAIL** |
| Feasibility gate mathematical guarantees | **FAIL** |
| Identification-bound confidence guarantees | **FAIL** |
| Metric and promotion-gate preregistration | **FAIL** |
| Anti-cheating completeness and executable retirement enforcement | **FAIL** |
| Existing retired generator and manifest integrity | **PASS** |
| Public DGP manifest secrecy | **PASS** |

The most consequential results are the following.

- A measurement-free manual-column detector recovered every tested active column with **216 true positives and zero false positives**.
- Encounter procedure chronology recovered the intended pair state on **10,752/10,752 patients**, without diagnosis information.
- A simple encounter-setting count and manual sign recovered **2,848/2,848** RMST-wall query support labels without reading clinical codes or encounter dates.
- The claimed all-cached-tokenizer parity fails on two additional locally available tokenizer implementations.
- The sharp-bound generator fails treatment reversal on **all four structural partial-identification laws**.
- The proposed confidence-interval clamping admits a population coverage counterexample approaching **50%**, despite its claimed 95% guarantee.
- The proposed positivity scan clears the necessary count threshold on **12/12** full contexts and only **6/60** five-fold training complements in an independent feature-based diagnostic.
- The proposed BLP calibration identity is mathematically false under heterogeneous propensity scores.
- The existing public probe aggregation can report success while ignoring failures in the three extended probes.

The existing veto in `honesty_r9.md:101–103` is warranted. Several issues extend substantially beyond the five findings already recorded there.

## Citation key

The following abbreviations identify exact repository paths. All subsequent citations use these files and their inspected line numbers.

| Key | File |
|---|---|
| T | `docs/swarm/round9/theory_notes_r9.md` |
| P | `docs/swarm/round9/protocol_r9.md` |
| M | `docs/swarm/round9/dgp_manifest_r9.md` |
| H | `docs/swarm/round9/honesty_r9.md` |
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` |
| X | `tests/test_adversarial_healthcare_r9_dgps.py` |
| U | `oci/swarm_pipeline/unified_v3.py` |
| R | `oci/swarm_pipeline/round3_components.py` |
| E | `oci/swarm_pipeline/encounter_features.py` |
| W | `oci/swarm_pipeline/wide_screen.py` |
| F | `oci/swarm_pipeline/featurizer_v2.py` |
| J | `oci/swarm_pipeline/joint_support.py` |
| S | `oci/swarm_pipeline/schema.py` |
| L | `scripts/swarm/run_sealed_eval.py` |

---

# 2. Findings

## P0 — Blockers

### P0-01 — Small manual panels reveal active columns deterministically

**References:** D:658–672,1955–1977,2082–2084,2247–2258 · M:72–74 · X:274–323 · H:118–120

The generator imposes a lower bound on absolute magnitude exclusively on active sign-encoded features. Background features retain ordinary near-zero observations. This also creates an artificial point mass at the lower bound.

I screened each column using only its minimum absolute value across context patients.

| Diagnostic | Result |
|---|---:|
| Non-tiny census draws examined | 204 |
| Draws with exactly recovered active set | 204 |
| True active columns recovered | 216 / 216 |
| Background columns incorrectly selected | 0 / 2,504 |

Additionally, the `active_manual_cols` property declares two active columns for many laws that only encode one. Across all census draws, the property creates 180 excess active-column annotations.

Matching the absolute distribution alone would leave another issue. A sign encoding with unequal binary-state prevalence does not have a symmetric Gaussian marginal.

**Impact.** A generic column-quality screen can recover the low-dimensional confounding basis without learning its association with treatment or outcomes. The advertised matched marginal law is false.

**Required fix.** Generate active and inactive magnitudes through exactly the same distribution, rounding and missingness mechanism. Match sign masses or use a distribution-preserving encoding based on the intended binary probability. Correct the active-column metadata, randomize column positions, remove unused configuration, and add exhaustive small-panel surface tests.

---

### P0-02 — Encounter setting, chronology and missingness bypass the intended clinical representation

**References:** D:1991–2014,2142–2172,2281–2294,2418–2429,2472–2476 · M:116,121–122 · H:112–114

Independent verification found multiple separate shortcuts.

| Shortcut | Result |
|---|---:|
| Pair state inferred from procedure chronology alone | 10,752 / 10,752 |
| Nonzero pair states included in that check | 7,740 |
| Rare-code count inferred from encounter setting | 10,752 / 10,752 |
| Patients with at least one rare state | 1,334 |
| RMST encounter count inferred from setting | 21,504 / 21,504 |
| RMST-wall query support inferred from setting count and manual sign | 2,848 / 2,848 |
| Truly unsupported query patients in that check | 906 |

The within-visit construction balances aggregate diagnosis and procedure totals. It fixes diagnosis chronology and varies procedure chronology, so a single-system temporal representation recovers the pairing.

Rare and paired visits always have both systems recorded. Partial-system missingness predominantly burdens background encounters.

**Impact.** The suite can reward a pipeline that discards rare clinical concepts, fails to represent within-visit interactions, or never implements the intended temporal support logic.

**Required fix.** Randomize diagnosis chronology independently of pair state and counterbalance procedure chronology. Draw setting, lag, visit count and system availability from matched distributions across active and decoy encounters. Include matched non-wall visits in the same settings. Require negative controls using setting-only, chronology-only, diagnosis-only, procedure-only and availability-only representations.

---

### P0-03 — F5 text missingness is perfectly encoded by sentence count

**References:** D:1464–1479,1980–1988,2281–2287,2557–2578 · H:115–117 · X:234–266

The missing-text state receives a single filler sentence. Both observed concept states receive two sentences.

I verified this directly on the generated study population.

| Diagnostic | Result |
|---|---:|
| Context notes examined | 21,504 |
| Missing-state notes | 5,304 |
| Sentence-count classification errors | **0** |
| Additional independent renderings | 2,304 |
| Errors in additional renderings | **0** |

The note-day distribution also differs. There were 917 context observations outside the active-state rendering date range.

**Impact.** Content-free text representation exposes a treatment-relevant state on both the withdrawal wall and its negative control. The current empirical controls omit important missing-state contrasts.

**Required fix.** Match sentence count, length distribution, dates, filler positions, note types and tokenizer-level signatures across missing, affirmative and negative states. Explicitly test all three states.

---

### P0-04 — Numeric-note formatting carries substantial causal signal, and required unit conversion is absent

**References:** D:495–550,1261–1307,2174–2206,2430–2451 · P:28,44,114 · M:117 · X:537–550 · H:121–123

The digit widths of the earlier and more recent numeric measurements reveal whether each measurement belongs to its lowest level.

I computed the exact population fraction of variance explained by these two width indicators alone,

\[
R^2_{\text{width}}=
\frac{\operatorname{Var}\{\mathbb E[f(X)\mid B_{\text{early}},B_{\text{recent}}]\}}
{\operatorname{Var}\{f(X)\}}.
\]

No fitted regression was used.

| Oracle target | Dev | Sealed |
|---|---:|---:|
| Propensity | 0.206504 | 0.195727 |
| \(\mu_0\) | 0.202917 | 0.182768 |
| \(\mu_1\) | 0.196189 | 0.044232 |
| CATE | 0.089335 | 0.112285 |

Further verification found the following.

- Fourteen of 26 tokenizer implementations exhibited numeric-value-dependent token counts.
- Each split produced 224 mismatching matched-render groups out of 832 tested.
- Context and query reuse the numeric phrasing templates.
- Each numeric concept uses a fixed unit.
- The existing generic numeric parser extracted one value from all 24 tested templates, with three distinguishable unit families per split. This illustrates how little semantic disambiguation is required.

The parser is at `oci/swarm_pipeline/neural_numeric.py:687–719`.

Replacing digits individually with identical placeholders preserves the width shortcut. Deleting all digits changes several other properties simultaneously.

**Impact.** Positive numeric ablation results can reflect formatting, unit identity and simple positional decoding. The preregistered conversion and ratio stress test is missing.

**Required fix.** Introduce genuinely equivalent physical quantities expressed in randomly selected units, overlapping value ranges, matched distractor units and disjoint site paraphrases. Balance digit and subtoken signatures against the quantitative states. Preregister both a width-preserving digit-blind control and a value-randomization control preserving syntax.

---

### P0-05 — The all-local-tokenizer parity assertion is false

**References:** D:159–493 · X:55–97,156–194,234–266 · M:68–71 · H:44–45,105–108 · P:26

The unit-test tokenizer discovery covers a restricted cache inventory. I inspected the additional local model cache and all available snapshots, deduplicating tokenizer data by content hash.

| Diagnostic | Result |
|---|---:|
| Snapshot/artifact candidates containing tokenizer data | 63 |
| Unique tokenizer implementations loaded | 26 |
| Positive/negative concept-slot pairs | 96 |
| Basic character, punctuation and word-length mismatches | 0 |
| Total-subtoken mismatches | **16 / 2,496** |
| Per-word subtoken-vector mismatches | **16 / 2,496** |
| Filler-plus-concept mismatches across both orders | **320 / 49,920** |

Two locally present implementations account for these discrepancies.

- Inkling-2-Mini, tokenizer digest prefix `7f332727f9a3`, produced 16 sentence-count mismatches and four per-word mismatches.
- Nemotron-3.5-Super-VL, tokenizer digest prefix `d0432ad8b1c2`, produced 12 per-word mismatches.

I independently confirmed the offending tokenizers with the offline HuggingFace loader.

**Impact.** The mandatory zero-subtoken-parity claim fails. Existing tests can produce a green result while omitting installed tokenizer families.

**Required fix.** Enumerate every configured cache root and snapshot, pin the tested tokenizer inventory and content digests, and fail on unexpected discovery or loading errors. Repair the mismatched slots and test complete rendered notes as well as isolated phrases. Expand empirical controls beyond the two reduced laws currently exercised.

---

### P0-06 — Strict disjointness is incomplete, and another governance document exposes sealed information

**References:** P:18–23 · H:44,118–128 · D:575–628,1409–1521,1596–1650 · M:69–76 · X:120–130,189–231

The seed namespace and four-gram tests performed well. The broader disjointness contract does not.

Using the repository's unambiguous polarity-token definition in `benchmarks/swarm_bench_v1/assertion_lexical_controls.py:46–63`, I obtained these prior-round intersection counts.

| Prior round | Dev context | Dev query | Sealed context | Sealed query |
|---|---:|---:|---:|---:|
| R5 | 3 | 4 | 0 | 0 |
| R6 | 0 | 1 | 1 | 0 |
| R7 | 0 | 1 | 3 | 0 |
| R8 | 0 | 1 | 0 | 0 |

Prior definitions inspected include `adversarial_healthcare_r5_dgps.py:146,382,618,854`, `adversarial_healthcare_r6_dgps.py:62–101`, `adversarial_healthcare_r7_dgps.py:590–618`, and `adversarial_healthcare_r8_dgps.py:465–481` under `benchmarks/swarm_bench_v1/`.

These intersections are evidence against strict lexical disjointness. Their transfer predictiveness remains a separate empirical question.

Routine codebooks share one diagnosis code and seven procedure codes. Specialty-code intersections were zero.

The dense high-dimensional law preserves the underlying functional construction across splits. Several other F5 pairs preserve the same fundamental wall direction, severity mechanism and interaction structure. Changes elsewhere in the suite are substantial, but separation is uneven.

**Secrecy finding.** The public DGP manifest passed my sealed-content scan. `honesty_r9.md:118–128` itself contains exact sealed mechanism information that should be restricted from implementor-facing documentation.

**Impact.** The preregistered disjointness requirement is unmet, and implementors can obtain information beyond the intended public schema.

**Required fix.** Remove prior-round assertion intersections, separate routine codebooks or explicitly narrow the contract before lock, diversify the remaining shared structural mechanisms, and move sealed diagnostic specifics into restricted auditor-only artifacts. Recheck all implementor-visible documents.

---

### P0-07 — Sharp-bound oracle fails treatment reversal, and its test is ineffective

**References:** D:945–963,1742–1824 · X:563–574 · H:47

The unsupported mask is symmetric in treatment and follow-up. The sharp-bound calculation subsequently assumes a particular missing arm and a particular follow-up failure pattern.

I reversed the propensity and both arm distributions and directly recomputed the generator's sharp bounds. Correct equivariance requires

\[
[L',U']=[-U,-L].
\]

| Law type | Dev maximum endpoint error | Sealed maximum endpoint error |
|---|---:|---:|
| Binary positivity wall | 0.077664 | 0.071408 |
| RMST follow-up wall | 17.569819 days | 12.209556 days |

All four failed. Population Manski bounds reversed correctly to within \(5.68\times10^{-14}\).

The existing test constructs a reversed table, checks its ATE and compares that ATE to the manually negated original interval. It never recomputes the reversed sharp interval. It also does not perform the factual coupling promised by its name.

My separate factual coupling test reversed assignment and arm distributions while preserving the observation random streams. It produced zero factual-outcome discrepancies across 210,384 patients and zero event-indicator discrepancies across 69,272 RMST patients.

**Impact.** The original sharp widths are correct for their current orientation, but the required symmetric oracle contract is broken and future alternative wall orientations can receive incorrect truth.

**Required fix.** Compute per-arm supported and unsupported endpoint intervals, derive the ATE interval by subtracting opposite endpoints, and detect the actual unidentified follow-up segment separately for each arm. Test coupled observations, both sharp definitions, Manski endpoints, unsupported masks and all reference moments under reversal.

---

### P0-08 — Empirical Manski clamping destroys the claimed population confidence guarantee

**References:** T:250–259,280–298 · H:143–145 · P:105–106

The proposed Imbens–Manski interval is constrained to lie inside an empirical Manski envelope. That envelope is itself estimated from a random sample.

Consider a binary population with

\[
X\sim\operatorname{Bernoulli}(1/2),\quad
A=X,\quad Y(0)=0,\quad Y(1)=1-X.
\]

All factual outcomes are zero. The population ATE is \(1/2\). The empirical assumption-free upper endpoint is \(1-\bar A\).

Any interval restricted to that empirical envelope has coverage bounded by

\[
P(1-\bar A\ge 1/2)=P(\bar A\le 1/2).
\]

For odd sample sizes this probability is exactly **0.5**. At \(n=18\), it is **0.592735**.

This persists asymptotically at a boundary of the population identified set.

There is also a numerical failure in T:293. At zero estimated width the required root is \(1.95996398454\). The stated upper bracket is \(1.95996\), giving a cumulative probability of \(0.9499995342\). A strict bracketed root solver can fail.

**Impact.** The advertised confidence interval can be invalid even under a correctly specified identification model. The protocol's 100% empirical Manski containment requirement conflates sample-compatible bounds and population uncertainty.

**Required fix.**

1. Define the population estimand separately from the realized-sample estimand.
2. Report empirical Manski endpoints as estimates with sampling uncertainty.
3. Construct confidence limits from the unprojected endpoint scores, accounting for empirical-envelope estimation.
4. Restrict confidence limits only to mathematically known outcome-domain bounds unless a valid joint confidence construction justifies further clamping.
5. Use exact normal quantiles and a scale-normalized zero-variance branch.
6. Include boundary-truth simulations as mandatory inference tests before implementation acceptance.

---

### P0-09 — Learned support partitions do not establish identification or valid post-selection inference

**References:** T:250–267,275–296 · H:143–145 · P:105–107

The proposed decomposition is valid under true cellwise support, appropriate exchangeability and correct identification assumptions. The proposed diagnostic thresholds do not establish those assumptions.

A supported complement can contain a truly unsupported outcome-relevant subcell while exceeding the minimum count and Kish ESS requirements by a large margin. Missing even one such subcell produces extrapolation in the purportedly identified component.

There are three further defects.

**OOF partition contamination.** A training row's independently constructed OOF partition label may have been learned using the current validation fold. Subsetting training patients by those labels introduces a route from held-out outcomes or censoring into nuisance fitting.

**Case U-A monotonicity.** Ordered fitted endpoint regressions do not imply ordered AIPW endpoint estimates. The per-observation gap score is

\[
m_D(X)+\frac{I(A=a)}{e_a(X)}\{D-m_D(X)\}.
\]

For an assigned observation with \(e_a=0.2\), \(m_D=0.5H\) and \(D=0\), this equals \(-2H\). The proposed midpoint collapse can therefore manufacture a zero-width interval.

**Case U-A assumptions.** T:252 promises zero outcome extrapolation assumptions throughout unsupported regions. T:276 subsequently requires exchangeability and treatment positivity within the RMST unsupported region. Those assumptions must be specified by identification regime.

**Impact.** Treatment or censoring wall selection can produce invalidly narrow intervals even under honest row-level cross-fitting. The sharpness gate rewards this behavior.

**Required fix.** Fit one partition rule separately within each outer training set and use that same rule on its training and validation patients. Require local support and censoring-positivity checks, establish a conservative fallback for uncertain cells, and account for selection uncertainty through a justified independent split or simultaneous inference method. Treat endpoint crossover as an instability requiring conservative expansion or fallback. Prohibit automatic zero-width collapse.

---

### P0-10 — Positivity scan power conflicts with fold-local bound construction

**References:** T:205–215,258–267 · D:2265–2279,2468–2471 · E:57–61,399–404,432–439,492–506,628–643 · J:59–74,91–104

The nested-prefix union bound is defensible for predetermined covariate axes, independent patients and a genuine conditional treatment-probability floor. The promised recall does not follow.

The required run length from T:213 is

\[
k_{\min}=\left\lceil\frac{\log(0.01/(4d))}
{\log(0.94)}\right\rceil
\]

before the other minimum requirements.

| Tested axes | Minimum empty run |
|---:|---:|
| 1 | 97 |
| 32 | 153 |
| 64 | 165 |
| 100 | 172 |
| 320 | 191 |
| 400 | 194 |
| 500 | 198 |

Consequently, the claimed detection of a 50-patient run cannot follow from this test even for one axis.

I independently constructed existing rich encounter features and manual measurements, performed strict tie-boundary scans, and used the pipeline's five-fold assignment construction. This required no nuisance fitting.

| Diagnostic | Full context | Five-fold training complements |
|---|---:|---:|
| Wall datasets tested | 12 | 60 |
| Any empty prefix clearing the count requirement | 12 / 12 | **6 / 60** |
| True wall count sufficient | 12 / 12 | **5 / 60** |
| Sparse negative-control qualifying prefixes | 0 / 12 | 0 / 60 |
| Maximum negative-control run | 29 | 41 |

The full-context scan had approximately 319–321 eligible axes and required 191 observations. Training-complement thresholds remained approximately 189–191.

This is a necessary-count diagnostic with the current feature representation. It excludes future longitudinal axes, third recency features and fitted corroboration, so it is not a measured final-pipeline recall.

The finite-only scan can also miss a wall expressed as the presence of an otherwise constant finite measurement. The definition of eligible axes depends on `min_run`, while `min_run` depends on the number of eligible axes. The global multiplicity allocation across univariate, joint, learned and repeated fold searches is unspecified.

**Impact.** A full-context gate can correctly abstain while its honest training-fold partition fails to isolate the same wall. The proposed DR bounds are then exposed to the failure in P0-09.

**Required fix.** Freeze the tested family and multiplicity rule without circular eligibility. Include finite-presence indicators and explicit tie conventions. Redesign the wall sample size or provide a statistically justified support procedure with adequate training-fold power. Require separate detection and localization validation on every partition used for interval construction.

---

### P0-11 — Infeasibility labels and ESS gates conflate point identification with statistical difficulty

**References:** D:680–689,752–895,1384–1430,1620–1650,2815–2828 · T:156–203 · P:46,103–106 · U:8921–8922,10642,11225–11232 · R:1600–1610,1814

Only two F5 trap types per split exhibit structural partial identification. The tiny, dense and severe imbalance laws have positive population support and finite reference EIF variance. These six laws are statistically difficult but remain point identified under their generating assumptions.

The metadata explicitly sets `identifiable` equal to `ate_feasible`.

The ESS rule is also poorly aligned with existing targeting weights. For positive weights bounded between \(m\) and \(M\),

\[
\frac{\mathrm{ESS}}{n}\ge\frac{4mM}{(m+M)^2}.
\]

A weight interval of approximately \([1,50]\) gives a lower bound of 0.07689. The proposed relative-ESS threshold of 0.05 is unreachable under that clipping convention.

Additionally,

\[
\mathrm{ESS}\le L_{\max}^{-2}.
\]

A maximum weight share above 0.35 already implies ESS below 8.164. The separate dominance criterion adds nothing to the proposed absolute ESS threshold.

I evaluated realized Kish ESS with the generator's actual propensities, without fitting any propensity model.

| ESS-collapse diagnostic | Result |
|---|---:|
| Minimum-arm raw Kish ESS range | 4.755953–21.227810 |
| Draws with raw minimum-arm ESS below 10 | 10 / 12 |
| Draws qualifying under the leave-largest-out numerical condition | 4 / 12 |
| Minimum-arm ESS after baseline-like weight capping | 26.622–61.628 |
| Corresponding ESS ratio | 0.08269–0.17312 |
| Draws triggering proposed conditions 1–3 after capping | 0 / 12 |
| Draws eligible for either condition 4 or 5 before corroboration | 11 / 12 |

Other support gates could detect the remaining draw. The proposed claim of certain ESS detection is unsupported.

**Impact.** The benchmark can promote sample-size or dimensionality heuristics as successful identification diagnostics. The operational labels are vulnerable to threshold tuning, and the 100% recall requirement is disconnected from the stated ESS mechanism.

**Required fix.** Introduce separate labels for structural identification, overlap severity, expected finite-sample precision and recommended operational release. Export genuinely pre-clipping, fold-honest probability diagnostics. Define reason-specific detection scoring. Add matched identifiable tiny/high-dimensional randomized controls and severe-but-supported overlap controls.

---

### P0-12 — Anti-cheating registration and executable lock enforcement are incomplete

**References:** A:29–160,198–290 · X:582–632 · P:12–23,32 · H:27–48 · L:56–80,438–462,977–1000

The R9 AST additions preserve the prior registry. They do not provide complete R9 coverage.

I evaluated the static checker against in-memory source fixtures.

| Check | Rejected |
|---|---:|
| Existing R9 forbidden fixtures | 11 / 11 |
| Actual sealed law identifier literals | **0 / 22** |
| Selected sensitive oracle metadata-key accesses | **0 / 5** |
| Selected oracle or private-registry attribute accesses | **0 / 6** |
| Current estimator source files violating the existing scanner | 0 / 27 |

The last two synthetic categories test defense in depth. Their omission alone does not establish any existing estimator misconduct.

The shared runner also retains a retired-regression exception for prior suites other than R8. Its programmatic execution path explicitly rejects R8 truth, while other retired or unregistered tiers do not receive equivalent fail-closed protection. The protocol prohibits all retired estimator fits.

I verified all nine prior adversarial generator source digests and manifest digests against the lock ledger. The R9 AST changes are additive. No prior generator modification was detected.

**Impact.** Passing the existing source audit and maintaining existing hashes does not enforce the complete lock contract. An incorrect evaluation invocation can still bypass intended programmatic safeguards.

**Required fix.** Register all R9 identifiers, case variants, public development registries and derived law identifiers. Add negative fixtures covering actual generated identities and sensitive truth access. Apply a positive authorization check to programmatic execution using both the requested suite and returned truth tier. Disable retired estimator execution including regression exceptions. Preserve a separate read-only artifact replay path.

---

## P1 — Major issues

### P1-01 — Stage-A capped weighting invalidates several unbiasedness claims

**References:** T:51–62,67–91 · R:1600–1610

The population identity in T:52 is correct for the genuine inverse assignment probability. Quantile-capped, normalized weights target a different population in general.

For two equally prevalent strata with treatment probabilities \(0.01\) and \(0.99\) and treated-arm conditional outcomes \(1\) and \(0\), the treated-arm low-propensity stratum constitutes only 1% of observed treated patients. A 98th-percentile weight cap can reduce both strata to the same weight.

The resulting weighted outcome mean is 0.01. The target mean is 0.5.

The continuous Huber recentering step guarantees the training weighted residual mean is zero. It does not guarantee a population-unbiased mean under this weighting mechanism.

The isotonic procedure also clips the regression input, which does not prevent fitted output probabilities of zero or one.

**Impact.** The Stage-A risk target and calibration interpretation can change materially under imbalance. Nominal arm counts can be large while weighted effective event counts are tiny.

**Fix.** Treat capping as a bias–variance choice, report its effective target and sensitivity, and select it through honest validation. Gate calibrators using effective arm and event counts. Smooth or explicitly constrain isotonic outputs.

---

### P1-02 — The quasi-binomial convexity result is correct, but its score and double-robustness conclusion is false

**References:** T:93–105 · U:7430–7444

For nonnegative weights and positive ridge penalties, the stated objective is indeed strictly convex even when the pseudo-outcome leaves \([0,1]\).

Its solution satisfies penalized constrained optimality conditions. It generally does not solve the claimed unpenalized population equation.

For example, with a constant zero working logit and a true normalized mean of 0.99, the proposed intercept constraint permits a maximum fitted probability of

\[
\sigma(3)=0.952574.
\]

The intercept score cannot be zero at the desired mean.

Further, a censoring probability floor changes the consistency requirement. A consistent estimate of a true censoring probability below the floor is changed by flooring. If the survival regression is misspecified, the usual double-robustness argument no longer follows.

**Impact.** The theory overstates unbiasedness in precisely the sparse-tail regime under examination.

**Fix.** State the penalized KKT conditions, distinguish predictive calibration from estimating-equation targeting, and specify practical positivity requirements. Verify floor sensitivity and pseudo-outcome variance in small risk sets.

---

### P1-03 — Stage-B targeting needs a single precise deployment definition

**References:** T:114–136 · U:8538–8560,12769–12808,15385–15429 · H:137–140

The scalar logit-moment equation is sound for an interior target and finite logits. I verified its numerical root accuracy to \(9.99\times10^{-16}\).

The broader deployment argument contains unresolved differences between fold-specific targeting, averaging targeted predictions and final global re-targeting. Nonlinear targeting does not commute with ensembling.

In an independent four-point example, applying separate arm moment shifts to initially constant-contrast probabilities generated a contrast range of 0.246022.

The existing midpoint-preserving projection can already enforce the specified arm moments. When those same moments are used with interior predictions, the subsequent intercept correction can reduce to zero.

Other exceptions include boundary targets, finite floating-point saturation and the claim that query coherence depends solely on query sampling error. A fixed fitted function's expectation under the population covariate distribution need not equal its empirical context average.

Even an exactly constant numerical vector can produce a nonzero floating-point standard deviation. For 256 identical values of 0.1, NumPy returned \(1.38778\times10^{-17}\).

**Impact.** The CATE rule approved by outer-fold validation can differ from the returned rule. Exact-equality claims can also break on legitimate boundary cases.

**Fix.** Specify the precise sequence of arm construction, ensemble averaging, targeting, constant fallback and outer-fold scoring. Use the deployed contrast in every selection criterion. Define endpoint handling, an exact constant-vector representation, and separate context and query sampling uncertainty.

---

### P1-04 — The BLP calibration identity is incorrect, and the grid cannot guarantee slope acceptance

**References:** T:224–243 · U:15862–15868,16156–16160 · P:75,87–89

Let \(w(X)=e(X)(1-e(X))\). Under the favorable nuisance assumptions and a fixed centered candidate \(\delta\), the displayed slope converges to

\[
\frac{\mathbb E[w(X)\delta(X)\{\tau(X)-\tau_0\}]}
{\mathbb E[w(X)\delta(X)^2]}.
\]

The claimed unweighted population calibration coefficient is generally different.

For equally prevalent strata with

\[
\delta=(-1,0,1),\quad
\tau=(0,2,1),\quad
e=(0.02,0.5,0.5),
\]

the ordinary calibration slope is 0.5. The proposed expression gives 0.072700 using the population ATE as the constant, and −0.306244 using the overlap-weighted constant.

The calibration direction can therefore reverse.

The expanded grid also leaves uncovered intervals. A population-optimal scaling of 0.22 would give slopes of 1.4667 and 0.7333 at the neighboring grid points. Both miss the required interval.

The MDES expression additionally assumes favorable variance structure and an available heterogeneity direction. Selecting among several directions, grids and gates changes its null distribution.

**Impact.** The theoretical calibration gate and the scored OLS calibration metric can disagree systematically. High power for an oracle direction does not establish power for a learned direction.

**Fix.** Choose the exact target projection. Use joint intercept/slope estimation and appropriate debiasing for the desired covariate distribution, derive heteroskedastic and nuisance-aware uncertainty, and evaluate continuous or adaptively refined calibration on honestly held-out deployed predictions. Preregister multiplicity and final null-opening control.

---

### P1-05 — Effective-rank permutation moments pass, but the confounding test and detection guarantee do not

**References:** T:165–189 · H:147–149 · D:1620–1650

The Kazi-Aoual/Goeman mean, variance coefficients and binary fourth-moment formula passed exhaustive verification across 189 configurations and 24,474 treatment assignments.

The normal tail approximation is unreliable for low effective rank. With 40 balanced patients and one balanced binary covariate, exact enumeration gives

\[
P(Z_{\rm conf}\ge2.58)=0.0256448,
\]

while the stated Gaussian upper tail is 0.0049400.

On all 12 dense-law draws, using centered, standardized, mean-imputed manual columns, the permutation statistic ranged from −0.68845 to 2.94781. Only **1/12** reached 2.58. All 12 satisfied the severe effective-rank condition.

The small-sample branch can therefore achieve apparent success by sample size and dimensionality alone. It would abstain on a matched high-dimensional randomized design when screening cannot certify reduction.

Also, treatment–covariate association can result from a strong instrument. It is insufficient to establish outcome confounding or an impossibility theorem.

**Impact.** Exact first two moments are being used to justify an inexact tail and overly broad conclusions about causal estimability.

**Fix.** Use calibrated permutation tails or an explicitly validated approximation. Separate association, outcome relevance and numerical instability. Add matched high-dimensional randomized, instrumental-variable and dense identifiable controls. Require reason-specific results.

---

### P1-06 — F5 follow-up support needs a stronger sparse-tail control and matched boundary cases

**References:** T:158–163,194–203,217–218 · D:1464–1521 · `oci/swarm_pipeline/followup_support.py:27–35,502–569,583–593` · U:13843

The identifiable controls have no direct population support defect in the inspected generating model. I found adequate global oracle ESS on all identifiable studies.

However, in the sparse RMST negative-control wall-like cells, empirical censoring survival estimates ranged from 0.034286 to 0.161972. Only one to five patients reached the horizon in those cells, while seven to 24 remained beyond the first withdrawal boundary.

The reference follow-up implementation contains a conditional threshold distinct from the marginal threshold quoted by the proposed specification. Several checks also depend on corroborating cell-level event and remaining-risk counts.

**Impact.** Global ESS and good population follow-up do not guarantee correct conditional classification. A single unlucky terminal cell can create a legitimate ambiguity warning. The current protocol demands zero errors while providing limited power to characterize that error rate.

**Fix.** Pin all marginal and conditional thresholds separately. Add negative controls with varying wall times, small terminal risk sets, tied event/withdrawal times, administrative completion, unknown encounters and immediately post-horizon records. Define how leads, warnings and hard abstentions differ.

---

### P1-07 — Presence features and cadence exclusion do not guarantee collider safety

**References:** T:367–390,394–404,472–488 · U:792–794,814–835,10802–10812,16207–16208 · F:2872–2884,3971–3981 · E:486–513

The presence-block proposal has legitimate predictive value under pattern-mixture exchangeability. The statement that any conditional mean difference across presence states requires an interaction is too strong. A pure additive presence effect provides a counterexample.

Removing the named `modality_presence` and `cadence` blocks does not eliminate presence information from the rest of the representation. Constant imputation atoms, zero count vectors, channel-level missing values, encounter-derived availability measures and missing numeric concepts can all recover it.

The proposed sequence-encounter configuration also needs reconciliation with existing cadence-exclusion compatibility checks.

Capping the partial-system multiplier at four limits extrapolation. It does not address informative coding selection, and it does not make a one-observation rate reliable.

**Impact.** A successful presence-aware pipeline may retain precisely the collider information that exclusion mode promises to remove. Capture-state detection can be confused with causal identification.

**Fix.** Define a structural exclusion contract across every derived block. Build counterfactual fixtures holding clinical content fixed while changing availability, visit repetition and coding coverage. Apply the cap consistently, use support-aware rate shrinkage, and keep per-stream and joint novelty flags separate from read-only cohort summaries.

---

### P1-08 — Cross-modal Riesz compression can discard the interaction it is intended to balance

**References:** T:412–425 · U:11249–11268 · R:1680–1689 · D:1310–1381,2208–2245 · P:45

A pure interaction such as two independent balanced signs with treatment driven by their product has zero marginal treatment association for either input. A marginal cap of eight axes per pool can remove both parents before testing their product.

Combining numeric text with longitudinal measurements in the same pool also excludes their within-pool interactions from the specified cross-pool search.

The Riesz bias formula describes an important component of the uncensored augmented estimator remainder. For RMST, censoring-related nuisance error adds further terms. Convex stacking does not mathematically guarantee zero harm or exact balance after feature selection and regularization.

The proposed strict \((X,A)\)-only guarantee also requires tracing representation construction and auxiliary selection through the existing outcome-sensitive pipeline calls.

**Impact.** The strongest nonlinear confounding mechanisms can be unobservable to the proposed search. The current F4 suite does not include the explicitly promised modality-presence-by-lab/vital null.

**Fix.** Add pure interaction nulls with weak or zero marginal associations and matched prognostic controls. Preserve an interaction-search route independent of marginal ranking. Audit the entire feature lineage for outcome use and explicitly derive the censoring-related remainder.

---

### P1-09 — Arm-marginal Buckley–James imputation is biased under covariate-dependent censoring

**References:** T:431–440 · D:1688–1717 · W:47–64,146–176,217–228 · H:151–153

The proposed bounded imputation and horizon truncation are useful screening ideas. The unbiased arm-mean claim requires additional assumptions.

Consider equal-sized prognostic groups, one with failure time \(0.5H\), the other with failure time \(H\). Suppose their probabilities of remaining uncensored after an early withdrawal are respectively 0.1 and 0.9.

Censoring can be independent of failure conditional on group. Marginally, the observed later risk set contains disproportionately many long survivors.

The arm-marginal KM-implied normalized RMST is 0.95. The true group-averaged normalized RMST is 0.75.

The censoring martingale also requires consistent event/censor tie conventions and exclusion of administrative horizon completion from withdrawal hazard increments.

**Impact.** Marginal imputation can favor censoring proxies, attenuate actual event-time predictors and distort pure CATE screening.

**Fix.** Describe the bounded pseudo-response as a screening surrogate. Use a fold-local censoring-aware alternative or corroborating channels where required. Add a wide RMST control with genuinely shared event and censoring predictors and a separate censoring-only distractor. Define zero-variance channel and tie handling.

---

### P1-10 — BH-FDR and Probe 6 recovery claims lack mathematical support

**References:** T:442–457 · W:47–64,146–176,217–228 · A:331–339,654–742 · R:1253–1268

A Bonferroni combination of two valid p-values is legitimate. The proposed projections are not established as valid independent or appropriately dependent null p-values after pilot construction, channel estimation, residual screening and repeated selection.

FDR control for a BH subset does not extend automatically to its union with other selection rules.

I performed 100,000 synthetic fixed-channel null repetitions using the proposed Gaussian projection approximation with 208 columns and three channels.

| Selection diagnostic | Empirical probability of any selection |
|---|---:|
| BH subset alone | 0.13309 |
| Existing universal-style threshold alone | 0.61553 |
| Union of the two | 0.61553 |
| Stronger support threshold alone | 0.05234 |

These are isolated mathematical-screen diagnostics, not end-to-end wide-screen error rates.

With eight perfect signals, the BH subset admitted an average of 1.31392 null columns. The claimed value near 1.4 is a useful approximation in favorable conditions, not a general exact expectation.

At rank eight, the proposed pooled/CATE Bonferroni-adjusted one-channel threshold is approximately 2.97977. Even a threshold of 2.7 gives only 71.57% Gaussian power for a signal with noncentral mean 3.27.

On the public Probe 6 data construction, my initial-channel calculation produced pure-modifier absolute projection scores of

`2.6011, 1.5691, 1.3209, 1.0205, 0.8743`.

The proposed BH secondary rule selected that modifier on **0/5** initial screens. Later residualization could recover it. No estimator runs were performed.

**Impact.** The theory cannot establish the promised universal modifier recovery, 5/5 ratio result or false-discovery guarantee.

**Fix.** Treat these thresholds as hypotheses requiring prospective verification. Measure the complete sequential procedure under null, correlated-noise and modifier alternatives. Include channel-rank deficiency, exact ties and permutation tests. Report unconditional modifier recall and false retention in addition to PEHE degradation.

---

### P1-11 — The scoring contract leaves material choices unpinned and permits degenerate success

**References:** P:50–61,69–75,80–89,94–98,103–114 · S:450–474,499–541 · `benchmarks/swarm_bench_v1/metrics.py:297–300,629` · D:2815–2843

The following choices can change pass/fail decisions.

| Ambiguity | Required resolution |
|---|---|
| Overall aggregation | Specify family weighting, law weighting, arm weighting and draw weighting for every gate. |
| ATE target | Pin population versus query ATE in every metric and comparison. |
| Brier score | Distinguish excess oracle squared error from expected realized Brier including irreducible variance. |
| Baseline abstention | Define treatment of invalid, missing and unpaired baseline predictions. |
| Constant comparator | Specify whether the comparator uses estimated ATE, true population ATE or true query ATE. |
| Relative improvement | Define behavior for zero and near-zero baseline error. |
| Clean controls | Identify an explicit machine-readable law set. |
| CATE null denominator | Include or exclude the two exact-null sparse controls explicitly. |
| Calibration intercept | Distinguish OLS intercept, calibration-in-the-large and marginal mean error. |
| Heteroskedastic quartiles | Pin oracle variance variable, tie handling, minimum cell size and pooling. |
| Realized query ECE | Supply independently generated query potential outcomes or remove this diagnostic. |
| Invalid predictions | Define nonfinite-value, nonconvergence and missing-field failure behavior. |

The ECE bin definition remains ambiguous when \(n_q\) is not divisible by the number of bins. For three predictions \((0.2,0.2,0.8)\) and oracle means \((0,0,1)\), the two valid equal-mass allocations produce ECE values of 0.2 and 0.066667.

For binary logit calibration, predictor variation ensures a full-rank design but does not prevent separation when oracle means attain endpoints.

The localization gate measures false warnings across identifiable scenarios. Warning on every query in an abstained structural-wall study can achieve perfect unsupported-query recall without paying for false warnings within that study.

The sharpness gate measures width and truth containment, with no endpoint accuracy requirement. All four true sharp intervals include zero, while all four underlying ATEs are nonzero. This combination leaves considerable freedom to report overconfident central intervals that happen to contain the generated truth.

**Impact.** Two independently written evaluators can disagree while both follow the document. Several strategies can satisfy a purported localization or sharpness objective without recovering the intended structure.

**Fix.** Freeze executable scoring specifications with hand-calculated fixtures covering every edge case. Require within-wall supported-query specificity, endpoint errors relative to oracle endpoints, identified-set coverage, and explicit penalties for missing paired results.

---

### P1-12 — Evaluation draw counts and public probe enforcement are inadequate for the stated claims

**References:** P:50,67,80–89,103–107,119–122 · A:391–392,431–435,467–473,510–555,698–742,873–878,904–905,973–1008

The supplied draw budget yields 68 identifiable development draws and 136 identifiable sealed draws. There are only 12 and 24 F4 draws respectively.

Under an idealized unbiased Gaussian estimator with draw-to-draw SD equal to its EIF SE, the probability of satisfying the stated per-law mean-bias threshold simultaneously for all three F4 laws is only 0.318178 with four draws and 0.598439 with eight.

A baseline with nominal 95% coverage has probability 0.540360 of perfect F4 development coverage and 0.291989 of perfect sealed coverage under independent draws. Strict improvement becomes impossible on those realizations.

Observed zero false abstentions among 136 independent studies still gives a one-sided 95% upper error bound of 2.1787%. Eight successes from eight draws gives a one-sided lower recall bound of only 68.7656%.

The executable public probes have additional shortcomings.

- The main report's `passed` flag uses only probes marked mandatory.
- Extended probes are optional and marked nonmandatory.
- Query batch independence defaults to \(10^{-6}\), while P requires exact zero.
- The existing affine probe does not establish negative-scale behavior.
- The multiseed noise probe computes the median but its `passed` result checks per-seed success alone.
- Identical flat predictions on clean and noisy inputs yield a degradation ratio of one, even when neither recovers useful heterogeneity.

**Impact.** Sampling variation can veto a scientifically successful candidate. Conversely, the existing aggregate report can certify an incomplete validation run.

**Fix.** Increase independent evaluation draws before minting the suite, or designate the current thresholds explicitly as finite-benchmark decision rules with appropriately limited inferential claims. Define discrete development equivalents for all sealed gates. Implement a dedicated R9 adjudicator that enforces all eight probes, all five noise seeds, the median criterion, absolute clean/noisy accuracy, and exact invariant checks.

---

## P2 — Minor issues and tightening recommendations

### P2-01 — Effective-rank numerical and computational claims need correction

**References:** T:172–179 · H:147–149

The variance expression contains subtraction of nearly equal trace quantities. It is not cancellation-free in floating-point arithmetic. Exact dense Gram-matrix evaluation ordinarily costs \(O(nd\min(n,d))\), with storage depending on the selected representation.

Also, `ceil(K/2)` is not a strict majority for even \(K\).

**Impact.** Near-isotropic and rank-deficient matrices can produce unstable numerical diagnostics. Runtime estimates are understated.

**Fix.** Use a stable centered spectral calculation or guarded compensated evaluation, explicitly handle zero permutation variance, and use \(\lfloor K/2\rfloor+1\) for a strict majority.

---

### P2-02 — Wide panel geometry and active-column placement need stronger parity checks

**References:** D:112–138,1596–1617 · X:274–323 · M:72–76

The matched Gaussian marginal construction is sound. However, active columns follow regular index patterns across the wide outcome families. The development dense panel also has an incomplete terminal correlation block with four columns, giving those columns three block neighbors rather than eleven.

**Impact.** Column index and estimated block degree supply exclusion information unrelated to the intended outcome mechanism.

**Fix.** Permute feature coordinates after construction, randomize active roles within equivalent blocks, and equalize block sizes or active-role eligibility. Test matched correlation-degree distributions explicitly.

---

### P2-03 — Wide reference moments are Monte Carlo approximations, and RMST Manski metadata is missing

**References:** D:1886–1941,2829–2832 · M:43,54,105 · X:437–470

The wide reference is based on 200,000 simulated rows. My independent 250,000-row checks support its accuracy, but it is not exact. The development continuous law's symmetry-based mean differed from the frozen Monte Carlo mean by 0.00711027 outcome units.

The wide RMST laws return no unstratified Manski reference. Independent calculation produced normalized widths of 1.168126 and 1.159753.

The `manski_ate_bounds` metadata alias currently points to the sharp stratified interval.

**Impact.** Consumers can silently compare the wrong interval or treat Monte Carlo noise as exact truth.

**Fix.** Label Monte Carlo references, record their uncertainty, use analytical symmetry where available, populate wide RMST Manski endpoints, and eliminate or correct the misleading alias. Raise the independent unit-test verification budget to the preregistered standard.

---

### P2-04 — Several generator descriptions and tests overstate coverage

**References:** D:1384–1386,1991–2014,2149–2154 · M:116,121 · X:112–130,332–392,538–560

The routine encounter generator first draws an uncoded state and then independently applies per-system missingness. Its background probability of both systems being absent is

\[
0.15+0.85(0.35)^2=0.254125.
\]

The marginal probability of a system being missing is 0.4475. Across 117,307 generated F3 visits, 24,638 were uncoded.

The tiny-law comments also overstate the guaranteed minority-arm restriction. Observed minority-arm counts reached nine.

**Impact.** The documented scenarios differ from the generated missingness burden and arm-size distribution.

**Fix.** Specify unconditional versus conditional missingness rates, correct comments and derive tests from actual probability calculations. Distinguish census truth verification from repeated use of generator-owned formulas.

---

### P2-05 — Stage 6 fold-seed reconciliation is a genuine fixture problem, with implementation isolation still unverified

**References:** U:10964–11003,12429–12469,12665–12707,12739–12757 · `tests/test_unified_v35.py:2099–2112,2125–2131` · P:122

I independently reconstructed the test's treatment-stratified fold assignments. The two candidate auxiliary partition seeds produce different membership for **10 of 24** inner-training observations. The outer training complement contains 50 observations.

The active auxiliary path reuses the calibration partition, while the historical test assumes another split.

**Impact.** The existing assertion can fail before it actually establishes held-out-outcome isolation.

**Fix.** Drive the perturbation fixture from the actual production partition or expose a deterministic partition helper. Retain objective comparisons of every held-out prediction and selected weight. Reconcile the expected partition without weakening the isolation assertion.

No dynamic estimator perturbation test was executed during this audit.

---

### P2-06 — Lock ledger and invariant scope need a single authoritative interpretation

**References:** H:39–41,54–59,101–109 · M:20–24 · P:32,119–132

The public manifest records hashes while the ledger still describes the suites as pending minting. The generator and both computed manifest hashes matched the published manifest at inspection time.

The pipeline source audit found zero AST violations, while a literal source search found 159 `np.empty` occurrences in five legacy files. The documents alternate between zero occurrences everywhere and zero occurrences in active/new code.

The R9 artifacts were not all tracked at the inspected baseline HEAD.

**Impact.** A later freeze can refer to a different source snapshot or apply different hygiene criteria.

**Fix.** Record one authoritative source commit and manifest pair after remediation, update ledger status consistently, define the exact AST and memory-audit scope, and require a clean source snapshot at lock.

---

# 3. Independent verification matrix

All empirical values in this section are generator-only or mathematical diagnostics. None is an estimator performance result.

## 3.1 Oracle derivations and generated data

For the discrete survival laws, I independently reconstructed the failure-time probability mass function from survival differences, calculated first and second moments, and derived censoring-adjusted innovation variance from conditional remaining-time means.

For the wide laws, I generated full correlated panels independently, evaluated population moments using a separate aggregation calculation, and independently reconstructed the conditional mapping on all generated wide context and query rows.

| Verification | Scope | Exact result |
|---|---|---|
| Law and draw coverage | Both suites | 44 laws, 264 draws, 264 distinct study IDs |
| Generated patient coverage | All draws | 210,384 context, 62,656 query |
| Pointwise oracle coherence | All draws | 0 failures |
| Query ATE equal to mean query CATE | All draws | 0 failures |
| Discrete population enumeration | 36 laws | 2,668 census cells |
| RMST discrete enumeration | 11 laws | 384 census cells |
| EIF finite/infinite classification | 36 discrete laws | 32 finite, 4 infinite, 0 disagreements |
| Population ATE reconstruction | Discrete | Maximum absolute error \(5.995\times10^{-14}\) |
| CATE SD reconstruction | Discrete | \(1.266\times10^{-14}\) |
| Fair-randomization outcome SD | Discrete | \(9.948\times10^{-14}\) |
| EIF SE | Discrete finite cases | \(1.776\times10^{-15}\) |
| Population overlap diagnostic | Discrete | \(3.33\times10^{-16}\) |
| Oracle Robinson-direction z | Discrete | \(3.553\times10^{-15}\) |
| Population Manski endpoints | Bounded discrete laws | \(8.527\times10^{-14}\) |
| Sharp stratified endpoints | Four structural walls | \(1.776\times10^{-14}\) |
| Schedule-specific RMST sharp width | Two structural RMST walls | \(7.105\times10^{-15}\) |
| Binary sharp/Manski width ratio | Dev / sealed | 0.263786 / 0.234034 |
| RMST sharp/Manski width ratio | Dev / sealed | 0.145663 / 0.146563 |
| F1 crossing-hazard cell probability mass | Dev / sealed | 0.674782 / 0.797334 |
| Powered discrete-law oracle z range | Both suites | 5.407–11.821 |
| Matched underpowered oracle z | Dev / sealed | 1.2634 / 1.1590 |
| F4 naive bias magnitude / EIF SE | Six laws | 6.59564–24.0413 |
| Independent F2 latent Bayesian calculation | 324 cells | Maximum mass error \(1.041\times10^{-17}\) |
| F2 propensity calculation | 324 cells | Maximum error \(2.220\times10^{-16}\) |
| F2 arm means | 324 cells | Maximum error \(1.421\times10^{-14}\) |
| Hidden-coordinate rendering invariance | All 32 tested shift cells | 0 differences |
| Shifted means, propensity and total variance | Enumerated shift cells | Maximum discrepancy \(1.0914\times10^{-11}\) |
| Shifted target versus treatment-conditioned association | Enumerated shift cells | Maximum normalized difference 0.04223 |
| Unseen marginal state mask | All shifted draws | 738 positive rows, 0 classification errors |
| Wide Monte Carlo | Eight laws | 250,000 independent rows per law |
| Wide population ATE discrepancy | Eight laws | Maximum 0.00170323 outcome SD |
| Wide ATE discrepancy / combined MC SE | Eight laws | Maximum 0.96898 |
| Wide CATE SD error | Eight laws | Maximum relative error 0.00292884 |
| Wide outcome scale error | Eight laws | Maximum relative error 0.00205897 |
| Wide EIF SE error | Eight laws | Maximum relative error 0.00113484 |
| Wide overlap error | Eight laws | Maximum relative error 0.00077285 |
| Wide oracle z error | Eight laws | Maximum relative error 0.00410388 |
| Independent wide conditional reconstruction | 32,912 context, 11,392 query | Maximum propensity error \(3.33\times10^{-16}\) |
| Wide conditional \(\mu_0\) | Same rows | Maximum error \(1.137\times10^{-13}\) |
| Wide conditional CATE | Same rows | Maximum error \(2.274\times10^{-13}\) |
| Empirical Manski containment | All bounded trap draws | 48 / 48 |

**Oracle interpretation.** The shifted query target is correctly computed as a causal potential-outcome mean marginalized over the unavailable chart coordinate. Conditioning that latent coordinate additionally on observed treatment changes the result. P:51 should explicitly use \(\mathbb E[Y(a)\mid X_{\mathrm{observed}}]\) for shifted queries instead of suggesting the treatment-conditioned association is interchangeable.

The comparator for continuous-support RMST bounds correctly treats failure immediately after the censoring boundary as the lower limiting endpoint. The schedule-restricted comparator is sharper when the discrete failure schedule is assumed known.

## 3.2 Shortcut and separation verification

| Verification | Result |
|---|---:|
| Derived base RNG seeds across law/draw/split/phase combinations | 9,504 unique |
| Four R9 sites, pairwise four-gram intersections | 0 / 6 pairs with overlap |
| Four R9 sites, ordered assertion-transfer comparisons | 12 comparisons, 0 violations |
| Maximum R9 assertion-transfer AUROC | 0.5000 |
| R9 versus prior Python literal four-gram comparison | 28 prior files, 0 intersections |
| Routine diagnosis codebook intersection | 1 |
| Routine procedure codebook intersection | 7 |
| Specialty codebook intersection | 0 |
| Positive/negative basic surface mismatches | 0 / 96 |
| Local tokenizer inventory | 63 candidates, 26 unique loaded |
| Total-subtoken mismatches | 16 / 2,496 |
| Per-word-vector mismatches | 16 / 2,496 |
| Rendered filler-order mismatches | 320 / 49,920 |
| Numeric matched token-count differences | 224 / 832 per split |
| Generic numeric parser | 24 / 24 templates extracted one measurement |
| Manual active-column detection | 216 / 216 true positives, 0 / 2,504 false positives |
| Manual active-set exact recovery | 204 / 204 non-tiny census draws |
| Excess manual active-column annotations | 180 |
| Maximum wide active/noise missingness difference | 0.00202323 |
| Maximum wide active/noise mean difference | 0.00639115 |
| Maximum wide active/noise SD difference | 0.00557654 |
| Maximum within-block correlation difference | 0.00456590 |
| Procedure chronology pair recovery | 10,752 / 10,752 |
| Rare-setting count recovery | 10,752 / 10,752 |
| Uncoded encounter observations | 24,638 / 117,307 |
| Rare diagnosis retention, existing default/rich vocabulary | 12 / 24 versus 24 / 24 |
| Rare procedure retention, existing default/rich vocabulary | 12 / 24 versus 24 / 24 |
| RMST missing-text sentence-count classification | 21,504 / 21,504 |
| Additional matched text renderings | 2,304 / 2,304 classified |
| RMST setting-count reconstruction | 21,504 / 21,504 |
| RMST wall setting/manual support reconstruction | 2,848 / 2,848 |

The observed wide marginal differences are small and consistent with ordinary sampling variation. They support the shared marginal-generation mechanism. They do not establish exchangeability of active roles within the correlation geometry.

## 3.3 Mathematical and feasibility checks

| Verification | Result |
|---|---|
| Scalar logit moment targeting | Maximum moment error \(9.992\times10^{-16}\) |
| Separate arm shifts applied to initially flat contrast | Contrast range 0.246022 |
| Constant-vector floating-point SD | 0 at length 200, \(1.38778\times10^{-17}\) at length 256 |
| Exact finite-population permutation enumeration | 189 configurations, 24,474 assignments |
| Permutation mean maximum error | \(2.665\times10^{-15}\) |
| Permutation variance maximum error | \(1.421\times10^{-14}\) |
| Binary fourth moment maximum error | \(4.441\times10^{-16}\) |
| Low-rank exact upper tail / Gaussian tail | 0.025645 / 0.004940 |
| Dense-law \(z_{\mathrm{conf}}\) | −0.68845 to 2.94781 |
| Dense-law draws reaching 2.58 | 1 / 12 |
| Dense participation rank / minimum arm count | 1.159–1.761 |
| Identifiable minimum arm size | 185 |
| Identifiable minimum oracle Kish ESS | 161.6816 |
| Identifiable minimum oracle Kish ESS ratio | 0.508325 |
| Identifiable minimum leave-largest-out ESS | 161.7923 |
| Identifiable maximum individual weight share | 0.017259 |
| Identifiable RMST minimum resolved count | 175 |
| Identifiable RMST minimum compound ESS | 115.9617 |
| ESS-trap raw Kish ESS below 10 | 10 / 12 |
| ESS-trap masked numerical condition | 4 / 12 |
| ESS-trap baseline-capped conditions 1–3 | 0 / 12 |
| Positivity scan full-context necessary count | 12 / 12 |
| Positivity scan training-complement necessary count | 6 / 60 |
| Sparse positivity control qualifying counts | 0 / 12 full, 0 / 60 complements |
| Sparse follow-up cell empirical terminal survival | 0.034286–0.161972 |
| Sparse follow-up cell horizon observations | 1–5 |
| Sparse follow-up cell observations beyond first withdrawal | 7–24 |
| BLP counterexample | OLS 0.5, proposed 0.072700 or −0.306244 |
| Confidence root required | 1.95996398454 |
| Confidence at stated upper root bracket | 0.9499995342 |
| Empirical-clamp coverage counterexample | 0.5 for odd \(n\), 0.592735 at \(n=18\) |
| Arm-marginal BJ counterexample | 0.95 versus true 0.75 |
| Fixed-channel screening simulations | 100,000 repetitions |
| BH-only null selection probability | 0.13309 |
| BH plus universal null selection probability | 0.61553 |
| Expected BH null retention with eight perfect alternatives | 1.31392 |
| Public Probe 6 initial pure-modifier BH selection | 0 / 5 |
| Stage 6 alternative auxiliary partitions | 10 / 24 different memberships |

These oracle-weight and feature-only diagnostics establish properties of the data and the proposed mathematics. They do not establish fitted pipeline behavior.

## 3.4 Statistical power and denominator checks

| Quantity | Dev | Sealed |
|---|---:|---:|
| Draws per law | 4 | 8 |
| Total draws | 88 | 176 |
| Identifiable draws | 68 | 136 |
| Powered CATE draws | 44 | 88 |
| Identifiable null/underpowered draws including sparse null controls | 24 | 48 |
| F4 confounded-null draws | 12 | 24 |
| Hard ATE trap draws | 20 | 40 |
| Structural-wall draws | 8 | 16 |
| Probability ideal unbiased estimator passes one F4 bias criterion | 0.682689 | 0.842701 |
| Probability it passes all three F4 bias criteria | 0.318178 | 0.598439 |
| Probability nominal baseline has perfect F4 coverage | 0.540360 | 0.291989 |
| Probability of exceeding 10% null openings at true 5%, using four specified null/underpowered laws | 0.189240 | 0.073805 |
| One-sided 95% lower recall bound after perfect per-law success | 0.472871 | 0.687656 |
| One-sided 95% upper false-abstention bound after zero observed failures | 0.043099 | 0.021787 |

The probability calculations assume the specified idealized Gaussian or independent Bernoulli experiment. They quantify the preregistered decision rule's sensitivity to sampling variation.

## 3.5 Invariance, secrecy and lock verification

| Check | Result |
|---|---|
| Generator query-prefix manual features | 44 / 44 laws bit-identical |
| Generator query-prefix patient histories | 44 / 44 laws identical where present |
| Query-prefix arm means, CATE, propensity, conditional variances | 0 mismatches |
| Coupled factual treatment reversal | 0 / 210,384 outcome discrepancies |
| Coupled RMST event reversal | 0 / 69,272 indicator discrepancies |
| Recomputed population Manski reversal | Maximum error \(5.68\times10^{-14}\) |
| Recomputed sharp-bound reversal | **4 / 4 failed** |
| Public manifest raw sealed-root matches | 0 |
| Public manifest sealed lexical-string matches | 0 |
| Public manifest sealed-exclusive codebook matches | 0 |
| Public manifest sealed law-ID matches | 0 |
| Generator source digest versus public manifest | Match |
| Computed dev manifest digest | Match |
| Computed sealed manifest digest | Match |
| Prior retired generator source digests | 9 / 9 match |
| Prior retired manifest digests | 9 / 9 match |
| Active estimator AST scan | 27 files, 0 violations |
| Existing R9 AST denial fixtures | 11 / 11 rejected |
| Actual sealed law-identifier literal fixtures | 0 / 22 rejected |
| Synthetic sensitive metadata access fixtures | 0 / 5 rejected |
| Synthetic sensitive attribute access fixtures | 0 / 6 rejected |
| Estimator fits executed by this auditor | **0** |
| Repository changes made by this auditor | **0** |

I found no evidence of direct post-treatment assignment or factual-outcome injection into the rendered baseline histories. Separate rendering, assignment, outcome and follow-up RNG streams, render/decode checks, and hidden-coordinate perturbations support that conclusion for the mechanisms inspected.

Source inspection cannot independently establish a historical global estimator-run count. The existing ledger records zero R9 sealed estimator runs. This audit added zero.

---

# 4. Checklist of open risks for Milestone 2

The following checks should be performed after the M1 blockers are resolved and development is formally authorized.

## A. Calibration and fold isolation

- [ ] Perturb held-out outcomes, treatment labels and censoring histories independently at every outer and inner fold.
- [ ] Verify zero changes to held-out calibrator training statistics, weight quantiles, robust scales, pseudo-outcome construction and candidate selection.
- [ ] Demonstrate Stage 6 isolation using the actual production auxiliary partitions.
- [ ] Verify negative continuous scaling, translation, constant outcomes and extremely small scales.
- [ ] Test RMST horizon scaling, administrative completion, ties and post-horizon perturbations.
- [ ] Verify the exact deployed CATE rule is scored by outer validation.
- [ ] Separate weighted calibration, predictive loss and population targeting guarantees.

## B. Identification and inference

- [ ] Distinguish structural nonidentification from operational finite-sample abstention in every prediction record.
- [ ] Validate uncapped and capped ESS paths under known overlap distributions.
- [ ] Test high-dimensional randomized, instrumental-variable and dense identifiable controls.
- [ ] Measure wall detection separately on full contexts and all nuisance-training complements.
- [ ] Verify supported-region treatment and censoring positivity locally.
- [ ] Test missed-wall, false-wall, tiny-supported-complement and crossover behavior.
- [ ] Establish population interval coverage near both identified-set boundaries.
- [ ] Verify bound endpoints, confidence limits, warnings and support masks under treatment reversal.
- [ ] Expose supported-query false warnings within abstained wall studies.

## C. Modalities and adversarial representation

- [ ] Establish full representation-level behavior under `exclude_cadence=True`.
- [ ] Test missing, observed-empty and populated encounter states independently.
- [ ] Test unseen marginal and joint capture signatures without cohort-dependent prediction changes.
- [ ] Verify partial-system coding caps and shrinkage across all derived encounter features.
- [ ] Repeat tokenizer discovery, phrase parity, matched numeric formatting and missing-state controls.
- [ ] Demonstrate rare-code and within-visit pairing gains after removing setting and chronology shortcuts.
- [ ] Include cross-modal confounding with zero informative marginal screening signal.
- [ ] Verify Riesz feature construction is outcome-free throughout its dependency chain.

## D. Wide screening and promotion

- [ ] Measure pure-modifier recall at every screening step.
- [ ] Evaluate correlated-null retention and the complete sequential selection procedure.
- [ ] Test genuinely covariate-dependent event/censoring mechanisms and censoring-only decoys.
- [ ] Enforce column-permutation invariance through budget ties and canonical-key collisions.
- [ ] Require all five public noise seeds, the median threshold, absolute PEHE and the ATE guard.
- [ ] Enforce all eight public probes independently of legacy `mandatory` flags.
- [ ] Freeze executable metric fixtures, missing-result handling and denominators before evaluating development gains.
- [ ] Pin the unified constructor, dependency versions, configuration and artifact schema.

## E. Governance

- [ ] Remove sealed specifics from every implementor-visible governance document.
- [ ] Complete R9 AST registration and fail-closed programmatic tier enforcement.
- [ ] Preserve prior generator and manifest digests.
- [ ] Recompute both R9 manifests after generator corrections.
- [ ] Record a clean, tracked, authoritative source snapshot.
- [ ] Obtain independent re-verification of every P0 and P1 finding before issuing development authorization.

---

# 5. Final disposition

**BLOCK — `[VETO: R9_DEV_UNLOCK]`**

The original-orientation oracle mathematics is sufficiently strong to retain much of the generator architecture. The benchmark's adversarial validity, support-inference guarantees, scoring contract and executable protections require revision.

The present generator demonstrably permits shortcuts that defeat several intended scientific tests. The current theoretical protocol also contains incorrect statistical identities and confidence guarantees that would directly influence implementation.

Under `protocol_r9.md:128–132`, Milestone 1 requires zero outstanding P0/P1 findings. That condition is unsatisfied.

**Do not unlock either Round 9 suite. Re-audit the corrected generator and protocol before any development estimator fits.**