# Astra — Round 10 Audit #1d: Milestone 1d Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026 · Audited HEAD `4644f7654b2abad24902314512fdba5f06d6e406`**

## Executive Gate 1d Verdict

# **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**[R10_M1_LOCK] withheld. [VETO/HOLD: R10_SEALED_UNSEAL] remains strictly active.**

All **12/12 artifact and manifest commitments matched**, all **75/75 requested pytest cases passed**, and all **51/51 isolated test-function selections passed**. Every previously reported Audit #1c baseline perturbation now fails closed, and all 18 specifically requested interruption sequences passed through completed synthetic archive verification.

Independent adversarial testing nevertheless identified promotion-eligible invalid constructions and an additional persistent recovery failure.

The decisive findings are:

1. **P0-01 — The revised numeric boundary still contains mathematically false information-equivalence claims.** The seven registered ablations pass. An additional two-column interaction nevertheless retains substantial signal after removing the stripped-log column. The new documentation also incorrectly describes the mixed-feature representation as a lossless bijection.
2. **P0-03 — Numerically identical copied baseline predictions still earn promotion.** Changing a single synthetic JSON number from `14.0` to `14`, without changing its numerical value, defeats the revised fingerprint. Both threshold profiles return `11111` and `promotion_eligible=True`. Independent baseline execution and oracle authentication also remain incomplete.
3. **M1b-03 — Recovery fails across combined progress and nonce-turnover interruptions.** All nine requested resume-turnover pairs pass. Six additional physically reachable interruption sequences leave the archive unable to resume.
4. **P1-03 through P1-08 — Additional validation, consistency, accounting and provenance gaps remain.** These include invalid strict release states, contradictory interval evidence, replacement of independently recoverable study identities through unchecked overrides, and optional jobs-manifest enforcement.

### Consolidated disposition

| Severity | Closed this audit | Partial | Open without material remediation | Remaining |
|---|---:|---:|---:|---:|
| P0 | 0 | 2 | 0 | **2** |
| P1 | 0 | 7 | 0 | **7** |
| P2 | 1 | 0 | 0 | **0** |
| **Total** | **1** | **9** | **0** | **9** |

The remaining findings retain their original severity. Several residual failures differ from the original Audit #1c reproductions.

The eight previously closed Audit #1 findings and the four additional Audit #1c closures passed their scoped regression checks.

---

## 1. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `4644f7654b2abad24902314512fdba5f06d6e406` |
| Audit #1c ancestor | `f145e5bbd42f959ab3abc91a912a153a6c29385e` confirmed |
| Audit #1b ancestor | `9b6d52c02263fd655e820bffb52d8bca76ba2878` confirmed |
| Audit #1 ancestor | `9c331f9aceb76ba290182b8000a8b000eab413cf` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival HEAD to M1d `git diff … -- oci` | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted | **0 / 0 / 0** |
| Other files created, modified or deleted under `/data1/ken/pcori_dev/` | **0** |
| Python | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits | **0** |
| Production sealed executions / claims | **0 / 0** |
| Prohibited prose-suite access | **0** |
| Sealed-specific disclosures in this report | **0** |
| Synthetic archives and pytest cache | `/tmp/pytest_astra_r10_m1d` removed, absence verified |

I reviewed Audit #1c and the 12-file remediation diff from `f145e5bb` to `4644f765`, comprising 3,969 insertions and 588 deletions.

Verification used in-memory study regeneration, deterministic numerical diagnostics, exact grid arithmetic, source inspection, synthetic adjudicator records, serialized mock predictions and isolated crash-recovery archives.

### 1.1 Test execution

| Execution | Result |
|---|---:|
| `tests/test_r10_adjudicator.py` and `tests/test_r10_sealed_runner.py` combined | **75/75 passed** |
| Isolated adjudicator test-function selections | **32/32 passed** |
| Isolated sealed-runner test-function selections | **19/19 passed** |
| Total isolated `-k` selections | **51/51 passed** |
| Factual studies regenerated and validated across both suites | **360/360** |
| Law-level reproducibility and query-prefix checks | **60/60** |
| Capture-shift full/prefix digest distinction | **12/12** |
| Numeric control transformations | **72/72** |
| Requested single-interruption archives completed and verified | **9/9** |
| Requested ordered two-interruption archives completed and verified | **9/9** |
| Additional combined progress/turnover cases | **10/16 passed, 6 failed** |
| Sealed runner `--dry-run-plan` | Successful, 768 planned jobs |
| Frozen-estimator provenance at M1d | Correctly false with `PENDING_M3_FREEZE_COMMIT` |

All pytest invocations used `-o cache_dir=/tmp/pytest_astra_r10_m1d`.

The combined pytest run completed in 85.99 seconds. Individual parameter groups were additionally exercised through isolated test-function selections.

The generator test module contains fitted analyses. I executed its non-fitting mathematical, parsing, control, numerical screening, reversal, reproducibility and reference-verification portions separately. No fitted scientific-performance claim is independently certified by this audit.

---

## 2. Artifact and manifest commitments

### 2.1 File commitments and citation key

I checked both the working-tree bytes and the corresponding pinned Git objects. All ten files matched their submitted SHA-256 commitments exactly.

The abbreviations below identify repository-relative files throughout this report.

| Ref | Artifact | Recomputed SHA-256 | Result |
|---|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `cb18ade15b84d77dd3df69f61d96d979c878dd1f75f609d08fff9b7c6fde1569` | MATCH |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | MATCH |
| P | `docs/swarm/round10/protocol_r10.md` | `b95ea6c48c0b2f468e77bfd62f8d511534f1dd9203201c6f7ee5ea5af2cdbbf3` | MATCH |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `2f89b18d6f3a3a9a29d5d04b163d3da31e4b2ee7c3cb13022f8aea9726649e94` | MATCH |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `a717b15830ea26bb441388ca7cc3dd34937049e6a9ffe337edfc25187eb5fe86` | MATCH |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `e84772460a7604f0cf16a6da4ea82af428d5454440faefb5a47082fb5427e9c0` | MATCH |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `a69753e58de9071895fafca4c360445dacc5f7cd4787cdfe8e2a690dd8128067` | MATCH |
| J | `tests/test_r10_adjudicator.py` | `7746e08b3c7b399777ae64e24ab50dd4255c825cc47b30c0fa18252a634ed14a` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `92290da1f60bbeb83e8d11e77335c984782ee6575770c0953f9330de8a719c06` | MATCH |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | MATCH |

### 2.2 Live manifest commitments

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Both live manifest payloads independently reproduced their returned hashes under canonical JSON serialization. Both vocabulary commitments matched the manifest documentation.

Both manifests are bit-identical to Audit #1c.

After removing changed documentation strings and normalizing the local `_ratio_7lock` to `_ratio_6lock` helper rename, the generator's M1c and M1d executable ASTs are identical.

D:2314–2378,2813–2814,4236–4316; M:21–30.

**Artifact and manifest commitment verdict — 12/12 PASS.**

---

## 3. Complete 10-item Audit #1c remediation disposition matrix

| ID | Severity | Disposition | Independent evidence |
|---|---|---|---|
| **P0-01** | P0 | **PARTIAL** | Seven registered ablations pass all 378 independent population comparisons and 4,536 draw-level comparisons. Both scalar sentinels collapse under the runtime controls. The mixed-feature bijection and universal ablation wording are false. An additional two-column diagnostic reaches population \(r^2=0.131243\). P:45; M:64; D:2314–2337; T:1253–1316,1516–1619. |
| **P0-03** | P0 | **PARTIAL** | All requested residual perturbations rejected on both profiles. Actual M1d execution HEAD accepted. Numerically identical copied predictions earn `11111` through JSON number representation changes. A Git tree object is accepted as an execution commit. Inconsistent oracle truth and incorrect sealed tree declarations also survive relevant checks. R:310–398,3896–4025; S:643–700,4417–4430,4637–4640; J:2348–2464. |
| **P1-03** | P1 | **PARTIAL** | All eleven requested decision, degeneracy, activation and required-metric mutation families rejected on both profiles. Infinite F4 scaling evidence and omitted applicable arm-calibration fields still earn promotion. R:2429–2580,2700–2813,4053–4056; J:2466–2515. |
| **P1-04** | P1 | **PARTIAL** | All three prior state reproductions and gross coherence errors rejected. Strict S2 CATE differing from ATE, invalid context dispersion, contradictory abstention reasons and unreconciled subthreshold errors produce `11111`. R:1554–1583,2887–2948; `oci/swarm_pipeline/schema.py:1566–1576,1627–1655`. |
| **P1-05** | P1 | **PARTIAL** | Original near-boundary, deleted-CI, malformed-mask, wall-endpoint and stale released-coverage reproductions rejected. Simultaneously shortening declared dimensions and both wall masks passes. Contradictory absent-CI evidence and nonfinite wall summary fields pass. R:3181–3236,3243–3335,4849–4874,4919–4955. |
| **P1-06** | P1 | **PARTIAL** | A substituted standalone prefix digest now gives `11110`. Intact prefix archives pass both modes, and missing or altered files fail both modes. Unchecked expected-digest overrides restore `11111` despite disagreement with the independently recoverable digest. R:637–763,3542–3601; S:3253–3353,4441–4493. |
| **P1-07** | P1 | **PARTIAL** | Late oracle mismatch gives 2 scored and 1 failed. Final scorecard mismatch gives 3 scored, 0 failed and archive-level failure. Nine-job metadata attacks retain nine expected under authoritative inputs. Standalone 999 override rejected. Subgroup accounting, untrusted error counts and exception coverage remain inconsistent. R:3830–3877,5587–5625; S:3386–3490,3550–3590,3932–3940. |
| **P1-08** | P1 | **PARTIAL** | All five requested provenance mutation categories rejected on both profiles. Retained jobs manifests detected job-byte tampering. Removing or rebuilding the manifest despite a stale recorded aggregate permits `11111`. Candidate tree and configuration claims remain insufficiently authenticated. R:2180–2369,3542–3601,3650–3792,5809–5837,6427–6483. |
| **M1b-03** | P1 | **PARTIAL** | **9/9** requested single interruptions and **9/9** requested ordered resume pairs reached completion and passed both verification modes. **6/16** additional combined progress/turnover sequences failed on recovery. S:2153–2232,2435–2503,2770–2886; K:2343–2435. |
| **P2-03** | P2 | **CLOSED** | All five cited stale threshold, symmetry, helper-name and test-description locations corrected. The mathematical wave is even under whole-visit exchange. The remaining broader information-contract findings are recorded under P0-01. D:2337,2350,2378,2813–2814; T:10–11. |

---

## 4. P0-01 — Scientific and mathematical verification

**Disposition — PARTIAL, RELEASE BLOCKING**

### 4.1 Independent population and finite-draw reproduction

I independently implemented the cyclic character transition, mixed-family diagnostic, seven specified ablations and randomized-control calculations.

The independent population screen used 250,000 rows for each of the six numeric laws, with independent audit randomness. Each diagnostic was evaluated against all three oracle targets and all three measurement roles.

The finite-draw calculations were reconstructed from rendered measurement literals, separately for context and query partitions.

| Diagnostic | Population maximum \(r^2\) | Context maximum \(r^2\) | Query maximum \(r^2\) |
|---|---:|---:|---:|
| `mod3_no_dot` | 0.00002891 | 0.014348 | 0.055596 |
| `mod3_no_udir` | 0.00003047 | 0.010182 | 0.049465 |
| `mod3_sym` | 0.00006306 | 0.016851 | 0.040878 |
| `mix_no_width` | 0.00002802 | 0.010129 | 0.043011 |
| `mix_no_gap` | 0.00001937 | 0.014384 | 0.055258 |
| `mix_no_dint` | 0.00003357 | 0.009257 | 0.081767 |
| Lock-3 `bu_sign` | 0.00005580 | 0.009200 | 0.069925 |

All **378/378** population comparisons satisfy the requested 0.001 ceiling.

All **4,536/4,536** finite-draw comparisons satisfy the M1d screening limits of 0.05 for context and 0.085 for query.

The maximum finite-draw value of 0.081767 concerns the expanded M1d ablation diagnostics. The separate registered 58-family battery retains its own 0.075 ceiling.

The distinction should remain explicit in documentation and test summaries.

### 4.2 Runtime-control reproduction

| Diagnostic | Factual population maximum \(r^2\) | Digit-blind scalar diagnostic | Randomized population maximum \(r^2\) | Randomized context maximum \(r^2\) | Randomized query maximum \(r^2\) |
|---|---:|---:|---:|---:|---:|
| Cyclic transition | 0.287504 | Constant zero | 0.00002823 | 0.028619 | 0.072924 |
| Mixed interaction | 0.465395 | Constant zero | 0.00003127 | 0.017248 | 0.066346 |

All **108/108** randomized population comparisons satisfy the 0.001 ceiling.

All **1,296/1,296** randomized finite-draw comparisons satisfy their applicable screening limits.

I additionally verified:

- All 72 transformed studies preserve factual study identity.
- All 72 transformations preserve treatment and observed outcome arrays.
- All literal replacements remain confined to the intended numeric measurement spans.
- Randomization preserves each applicable measurement-pool multiset.
- The blinded measurement literals are uniformly `"0.00"`.
- The production parser recognizes and reconciles all **290,880/290,880** factual measurement spans.
- Rendered context/query word and whitespace four-gram intersections are empty on **36/36** numeric draws.

The scalar diagnostics genuinely collapse under blinding. A constant diagnostic has zero predictive variation, with undefined ordinary Pearson correlation.

**Important qualification.** The raw mixed-feature tuple itself is not constant under blinding. `tf_width_raw` continues to encode unit-label direction. It varied in **216/216** finite-draw role/partition checks. Its observed retained variation is consistent with the single-lock null result.

The documentation should distinguish collapse of the selected scalar interaction from destruction of every component of its input representation.

D:3587–3748; T:889–950,1253–1316,1336–1422,1547–1619.

### 4.3 Factual signal retained by the permitted diagnostics

| Diagnostic | Population best-role \(r^2\) range | Context best-role \(r^2\) range | Query best-role \(r^2\) range |
|---|---:|---:|---:|
| Cyclic character transition | 0.1343–0.2875 | 0.1142–0.3481 | 0.0705–0.4218 |
| Mixed interaction | 0.2130–0.4654 | 0.1823–0.5375 | 0.1576–0.6037 |

These results confirm Audit #1c's substantive observation. The permitted proxies retain systematic signal across all three targets.

Best-role selection is an association diagnostic. It does not establish held-out model accuracy or practical transfer performance.

The independent signed-leading-character population maximum was **0.00397872**, below the registered 0.005 figure. Its query maximum was **0.05363746**. The revised distinction between population and finite-draw results is justified.

### 4.4 Six-lock mathematics and smoothness

The six original symmetry arguments continue to hold for their specified information classes.

| Mathematical check | Maximum observed absolute discrepancy |
|---|---:|
| Weighted centered conditional mean | \(4.49\times10^{-14}\) |
| Weighted standardized third central moment, positive-variance cases | \(3.64\times10^{-16}\) |
| Unit-complement reflection | \(1.16\times10^{-11}\) |
| Display-exchange reflection | \(1.69\times10^{-11}\) |
| Mantissa-exchange reflection | \(1.14\times10^{-11}\) |
| Decimal-placement reflection | \(1.96\times10^{-11}\) |
| Whole-visit evenness | \(2.18\times10^{-11}\) |
| Same-unit deviation | **0** |

The weighted grid calculation used actual rounded log-bin probabilities, including boundary masses.

The simultaneous reflection argument must operate across all active contributions to a nonlinear target. Conditioning on information sufficient to recover contributions from other roles requires care when stating a zero conditional-mean theorem.

The independent non-fitting execution also passed:

- Six numeric 250,000-row reference-verification checks.
- Scalar/vector displayed-value canonicalization.
- All 756 registered mapped smoothness checks.
- The registered 36-additive and 22-same-sign family counts.
- The three registered 58-family screening tiers.
- The previous Audit #1b attack checks.
- Exact sharp and schedule-sharp treatment-reversal assertions and their companion Manski tolerance checks.

Both numerical cutoff configurations lie beyond the relevant binary64 exponential-underflow boundary.

**M1b-01 remains CLOSED.** The analytic compact-support argument remains valid for the mathematical wave.

D:2266–2279,2314–2414,2813–2836; T:1088–1333,1774–1784,1877–1922,2124–2159.

### 4.5 Residual defect A — The claimed lossless bijection is false

P:45 and M:64 describe the three-column mixed representation as a lossless bijection with the exact unsigned logarithmic canonical fold-change.

I tested the discrete-grid mapping using exact integer ratios and signed display gaps.

For the tested grids, the full tuple contains sufficient information to recover the unsigned ratio on opposite-unit rows. The reverse mapping is not unique.

A direct counterexample follows from common rescaling.

Hold the unit direction fixed and select unequal attainable mantissas. Compare two pairs whose decimal placements agree within each pair, while both displays in the second pair are shifted by one decimal decade.

The unsigned canonical fold-change remains identical. The stripped-mantissa log difference remains identical. The signed raw display gap changes by a factor of ten.

Consequently, distinct mixed-feature tuples map to the same unsigned fold-change.

This counterexample exists in **6/6** role-specific display grids.

The correct mathematical description is that the mixed representation can determine the target ratio on the applicable support. A bijection requires an additional reverse-uniqueness property that fails here.

A related issue affects the claim that the four named components determine every absolute canonical pair. On matching-unit rows, zero unit direction does not distinguish the two possible common unit assignments. The construction remains neutral on those rows, but their absolute canonical pairs need not coincide.

### 4.6 Residual defect B — A dropped feature column does not necessarily remove its physical information

The newly registered `mix_no_dint` sentinel retains only the absolute-gap classification derived from the raw-gap feature.

That operation also discards its direction.

I independently tested the following alternative using two existing registered columns:

\[
F_{\mathrm{raw}}=
\operatorname{sign}(\mathrm{tf\_width\_raw})
\operatorname{sign}(\mathrm{tf\_ss\_raw\_lin})
\mathbf 1\{|\mathrm{tf\_ss\_raw\_lin}|<1\}.
\]

The threshold is an independently selected audit constant. This diagnostic requires no fitted model, no stripped-log feature and no outcome-derived weights.

| Independent two-column diagnostic | Result |
|---|---:|
| Population maximum \(r^2\) | **0.131243** |
| Population minimum best-role \(r^2\) across all law/target combinations | **0.056972** |
| Population best-role comparisons above 0.05 | **18/18** |
| Context maximum \(r^2\) | 0.152434 |
| Query maximum \(r^2\) | 0.180467 |
| Mean context best-role \(r^2\) | 0.084183 |
| Mean query best-role \(r^2\) | 0.086602 |

The signed raw difference retains information about digit direction and decimal placement. Small absolute gaps can themselves reveal information about the decimal-placement relationship.

This result does **not** falsify the genuine conditional-mean-zero theorems for the precisely defined symmetry-invariant feature classes. It demonstrates that omission of a named column from the mixed representation cannot be equated with omission of the corresponding latent physical component.

The result directly contradicts an unrestricted interpretation of the new single-component ablation guarantee.

### 4.7 Residual defect C — Significant-figure and sampling terminology

The categorical transition uses the leading displayed character. Ordinary rounding to one significant figure can change the leading character.

I found distinct leading-character classes that become indistinguishable under conventional one-significant-figure rounding in **6/6** role-specific grids.

The stated measurability claim is defensible if \(Q_1\) explicitly means leading-significand truncation together with the required exponent information. It is not justified for an unspecified conventional rounding operator.

The documentation's \(O(1/n)\) sampling-fluctuation statement also needs qualification. Under an exact population null, sample squared correlation has the familiar \(O_p(1/n)\) scale. For fixed nonzero population correlation, the deviation of sample squared correlation from its population value generally has \(O_p(n^{-1/2})\) scale.

### 4.8 Required correction

Before numeric lock approval:

1. Define the excluded information classes through explicit generated sigma-algebras or invariance conditions, including the treatment of multiple roles.
2. Replace the bijection claim with the actual recoverability statement.
3. Specify the significant-digit operator exactly.
4. Restrict the empirical annihilation claims to the tested scalar diagnostics and their stated sampling criteria.
5. Add the signed-raw-gap diagnostic and systematic retained-column interaction checks to the registered battery.
6. Explicitly classify diagnostics that retain all necessary physical information despite using fewer engineered columns.
7. Recommit the corrected documentation and tests. Recompute scientific commitments if any generator behavior changes.

A scientifically defensible permission boundary can allow proxies of this type. The current broad mathematical wording does not yet establish that boundary consistently.

**P0-01 remains PARTIAL.**

---

## 5. P0-03 — Dual-baseline authentication and prediction distinctness

**Disposition — PARTIAL, RELEASE BLOCKING**

All adjudicator reproductions below used the passing synthetic fixtures with complete authenticated nine-probe Gate 6 evidence, unless otherwise stated.

Five-digit strings denote Gates 1–5 in order.

### 5.1 Complete Audit #1c residual reproduction

| Perturbation | Dev | Strict |
|---|---|---|
| Untouched passing fixture | `11111` | `11111` |
| Remove V35 estimator-config digest throughout | Rejected | Rejected |
| Remove R9 estimator-config digest throughout | Rejected | Rejected |
| Remove V35 study digest throughout | Rejected | Rejected |
| Remove R9 study digest throughout | Rejected | Rejected |
| Arbitrary uniform V35 commit, checkpoint rebuilt | `00000` | `00000` |
| Arbitrary uniform R9 commit, checkpoint rebuilt | `00000` | `00000` |
| Incorrect declared V35 `oci/` tree | `00000` | `00000` |
| Incorrect declared R9 `oci/` tree | `00000` | `00000` |
| Explicit `strict_digest_ok=False` on R9 | `00000` | `00000` |
| Explicit `full_arg_validated=False` on R9 | `00000` | `00000` |
| Out-of-domain V35 prediction with stale validation | `00000` | `00000` |
| Out-of-domain R9 prediction with stale validation | `00000` | `00000` |
| Fake S1 with arbitrary reason and missing withholding evidence | `00000` | `00000` |
| Copy commonly released V35 predictions, retain R9 derived metrics | `00000` | `00000` |
| Copy V35 into R9, perturb `ate_err` by \(10^{-10}\) | `00000` | `00000` |
| Copy V35 into R9, perturb `pehe_scaled` by \(10^{-10}\) | `00000` | `00000` |
| Additional errored baseline ablation record | `00000` | `00000` |
| Actual M1d execution HEAD with matching archival tree | `11111` | `11111` |
| Actual M1d HEAD with explicit matching expected execution identity | `11111` | `11111` |

Both deletion and explicit `None` of `baseline_config_provenance` fail sealed provenance verification.

This is substantial remediation of the original defect.

R:332–398,3650–3719,3896–4025; S:675–701; J:2348–2464; K:2437–2461.

### 5.2 Independent implementation and configuration identity

Both default configurations independently reproduced the frozen commitments.

| Baseline | Recomputed configuration SHA-256 |
|---|---|
| V35 | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` |
| R9 | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` |

The baseline scoring path now accepts the actual M1d execution commit because its resolved estimator tree equals the archival tree.

The sealed runner separately represents:

- Execution HEAD.
- Candidate estimator freeze commit.
- Archival R9 baseline commit and estimator tree.
- Baseline default-configuration commitments.

Both the sealed scoring call and fresh-rescore call now pass execution HEAD as the expected execution identity for both baselines.

S:494–511,545–570,1468–1478,4637–4640,5223–5226.

The circular archival-commit requirement identified at M1c is corrected.

A residual implementation-attestation gap remains. In the future pinned-candidate branch, R:367–385 can substitute the candidate freeze tree for the archival estimator tree. The independent preservation of the historical baseline implementations must be established when candidate code changes.

The M1d pin cannot demonstrate that future equivalence because M3 remains unpinned.

### 5.3 New false pass — Numerically identical copied predictions

The revised fingerprint at R:3920–3940 serializes selected raw fields with JSON. R:3984–4008 then requires a difference in at least one comparison.

I reproduced the following construction independently:

1. Start with the passing V35 baseline map.
2. Copy it into the R9 baseline role.
3. Supply the expected R9 variant, frozen configuration, strict-schema evidence and coherent context metadata.
4. Rebuild every checkpoint configuration digest.
5. Confirm that the identical baseline copy is rejected.
6. Change one synthetic interval endpoint from floating-point `14.0` to integer `14`.

The numeric value, interval, coverage, ATE, CATE and arm predictions remain identical.

| Copied-baseline construction | Dev | Strict | Promotion |
|---|---|---|---|
| Exact copy | `00000` | `00000` | No |
| Change derived `ate_err` by \(10^{-10}\) | `00000` | `00000` | No |
| Change derived `pehe_scaled` by \(10^{-10}\) | `00000` | `00000` | No |
| Change `14.0` to `14` | **`11111`** | **`11111`** | **Yes** |
| Change released `abstention_reason` from null to empty string | **`11111`** | **`11111`** | **Yes** |
| Change released `abstention_reason` to an arbitrary string | **`11111`** | **`11111`** | **Yes** |
| Change one `ate_se` by \(10^{-10}\) | **`11111`** | **`11111`** | **Yes** |
| Change one raw interval endpoint by \(10^{-10}\) | **`11111`** | **`11111`** | **Yes** |
| Change one ATE prediction by \(10^{-12}\) | **`11111`** | **`11111`** | **Yes** |
| Change a single arm prediction by \(10^{-14}\) | **`11111`** | **`11111`** | **Yes** |

The representation-only construction also reproduced through `compute_dev_scorecard()` using serialized job directories and generated jobs manifests, with the synthetic law provider isolated from production study generation.

The `14.0` to `14` reproduction is decisive. The compared numerical predictions are identical, while the serialized representations differ.

The arbitrary abstention-reason reproduction additionally demonstrates that invalid released-state metadata can supply the entire difference required to establish baseline independence.

### 5.4 New false pass — Baseline oracle substitution

I retained the baseline predictions, configuration and study digests while shifting R9's reported population ATE and recomputing the associated ATE error and coverage metrics consistently.

Both profiles returned `11111` and `promotion_eligible=True`.

The scorer verifies the factual study-input digest and recomputes derived errors against record-local oracle evidence. It does not independently establish that the oracle targets used by all three roles coincide with the prescribed law and draw.

Consequently, a consistently altered reference target can change the apparent comparator performance.

R:2599–2686,3542–3601,3761–3792.

### 5.5 New identity acceptance — A Git tree object is accepted as a commit

The execution identity helper resolves `<ref>:oci` without independently verifying that `<ref>` is a commit object.

I supplied the repository's actual root tree object as every R9 `commit_sha`, preserving the correct `oci_tree_sha1` and rebuilding checkpoint identities.

The submitted object was independently confirmed by `git cat-file -t` to be a **tree**.

Both profiles returned `11111` and `promotion_eligible=True`.

R:310–329,351–397.

The estimator-tree equality is genuine. The claim that this object identifies an execution commit is false.

### 5.6 Sealed provenance verification remains partially declarative

Using provenance captured from the actual clean M1d checkout and an isolated M1d-as-freeze verification check:

| Provenance modification | Result |
|---|---|
| Correct execution and tree declaration | Accepted |
| Delete `oci_tree_sha1` | Rejected |
| Replace `oci_tree_sha1` with an unrelated valid-format 40-hex string | **Accepted** |
| Delete `baseline_config_provenance` | Rejected |
| Set `baseline_config_provenance=None` | Rejected |

S:675–677 checks the tree identifier's syntax. It does not recompute the relationship between that identifier and the execution commit in the provenance verifier itself.

A retained authenticated claim detects subsequent changes to archived provenance through its run-metadata hash. I verified that additional protection. The standalone provenance predicate nevertheless accepts an inconsistent tree assertion.

Furthermore, S:1716–1751 excludes several newly added provenance fields from the deterministic job comparison list. S:4417–4430 reconstructs baseline configuration values from constants during fresh rescore and accepts a candidate configuration value supplied by disk when well-formed.

These findings concern the completeness of the attestation chain. They do not establish an authoritative production sealed false pass.

### 5.7 Required correction

1. Require an actual Git commit object for every execution commit assertion.
2. Authenticate recorded execution HEAD and estimator-tree identity against independently captured evidence.
3. Preserve archival baseline implementation identity independently of the candidate freeze tree.
4. Reconstruct the declared oracle truth and dimensions from the authoritative law and draw, or verify an independently committed oracle summary.
5. Compare canonical numerical predictions using an unambiguous representation consistent with the prediction schema.
6. Reject contradictory released-state metadata before constructing distinctness evidence.
7. Establish independent baseline production through authenticated execution records. A single scalar or serialization difference cannot establish independent execution.
8. Include all mandatory execution, configuration, input and checkpoint identity fields in the sealed deterministic rescore checks.

**P0-03 remains PARTIAL.**

---

## 6. P1 mandatory corrections

### 6.1 P1-03 — Exhaustive decision fields, degeneracy and activation

**Disposition — PARTIAL**

#### Audit #1c reproductions

| Mutation | Dev | Strict |
|---|---|---|
| `decision.selected_alpha=NaN` | `00000` | `00000` |
| `decision.q_arm_sub_max_err=+inf` | `00000` | `00000` |
| Released `point_estimate_withheld=True` | `00000` | `00000` |
| `cate_abstained="false"` | `00000` | `00000` |
| False binary-degeneracy claim hiding infinite slope | `00000` | `00000` |
| False CATE-degeneracy claim hiding infinite slope | `00000` | `00000` |
| Factual numeric activation `"false"` | `00000` | `00000` |
| Factual numeric activation NaN | `00000` | `00000` |
| Missing `flat_pehe` | `00000` | `00000` |
| Missing `query_ate_diff` | `00000` | `00000` |
| Missing `cate_bias_scaled` | `00000` | `00000` |

All eleven requested mutation families failed closed on both profiles.

Both invalid factual activation constructions received zero active-draw credit.

The revised scorer independently recalculates ordinary binary, continuous, RMST and CATE calibration degeneracy. Explicit infinite slopes are rejected, including under claimed degeneracy.

The strict prediction digest also rejected malformed activation types when I exercised the evaluation path with synthetic prediction objects.

#### Residual failure A — Nonfinite F4 normalization

Set `oracle.eif_se_n` to positive infinity throughout the candidate F4 subset.

Both profiles returned `11111` and `promotion_eligible=True`.

The computed normalized F4 bias and pooled RMS were **0.0**, despite nonzero raw errors.

The JSON-compatible string `"Infinity"` also produced `11111` and promotion eligibility on both profiles.

A finite, arbitrarily enlarged denominator likewise passed. Conversely, making the same denominator very small caused Gate 1 to fail, demonstrating that the submitted field materially controls adjudication.

R:4053–4056 uses `float()` and a lower floor without verifying finiteness, positivity, canonical numerical type or agreement with authoritative population evidence.

#### Residual failure B — Optional calibration evidence

On an ordinary nondegenerate binary release, removing any one of the following fields independently retained `11111` and promotion eligibility on both profiles:

- `binary_slope0`
- `binary_slope1`
- `binary_citl0`
- `binary_citl1`

The producer emits these fields at R:1685–1703. The scorer checks them conditionally at R:2729–2737.

Similarly, changing the recorded query dispersion fields to zero throughout varying S3 candidate predictions remained accepted.

#### Required correction

Validate every applicable producer-emitted numerical field before scoring. Require finite, positive, independently authenticated F4 denominators. Reconcile claimed dispersion and applicable arm-specific calibration summaries with the underlying arrays.

Undefined calibration quantities should be accepted only where their verified numerical definition permits them.

---

### 6.2 P1-04 — Complete S2/S3 contract and context coherence

**Disposition — PARTIAL**

#### Audit #1c reproductions

| Mutation | Dev | Strict |
|---|---|---|
| S2 missing alpha with coherent \(+0.01\) nonflat CATE modification | `00000` | `00000` |
| Grossly failing recomputed context coherence, summary true | `11011` | `11011` |
| Numeric control assigned S2 with varying CATE and null alpha | `00000` | `00000` |
| Grossly failing declared context ATE coherence error | `11011` | `11011` |
| Grossly failing declared query subtraction error | `11011` | `11011` |

All specifically requested prior state-contract failures are repaired.

#### Residual false passes

| Additional mutation | Dev | Strict |
|---|---|---|
| S2 constant CATE differing from reported ATE | **`11111`** | **`11111`** |
| S2 `ctx_cate_ptp=1.0` | **`11111`** | **`11111`** |
| S3 `ctx_cate_ptp=0.0`, positive context scale | **`11111`** | **`11111`** |
| S2 missing CATE abstention reason | **`11111`** | **`11111`** |
| S3 non-null CATE abstention reason | **`11111`** | **`11111`** |
| Remove strict `ctx_ate_coherence_err` | **`11111`** | **`11111`** |
| Remove `q_arm_sub_max_err` | **`11111`** | **`11111`** |
| Declared context error \(5\times10^{-7}\), recomputed error zero | **`11111`** | **`11111`** |
| Declared query subtraction error \(5\times10^{-9}\), actual error effectively zero | **`11111`** | **`11111`** |
| Contradictory `validation.state_issues` | **`11111`** | **`11111`** |

All these `11111` outcomes retained promotion eligibility.

For the S2 constant-CATE reproduction, I moved the reported ATE by 0.001 on one synthetic record and recomputed the associated ATE and flat-prediction metrics. The unchanged CATE vector remained exactly flat, while no longer equalling the ATE.

The strict schema requires exact equality of the S2 CATE vector and released ATE.

The worker also enforces context dispersion and state-specific reasons. R:2887–2948 does not fully reproduce those requirements at score time.

In particular, the submitted and recomputed context error quantities are separately compared to a performance threshold. Their consistency with one another is insufficiently checked.

The archived schema specifies a substantially tighter numerical reconciliation tolerance for this evidence.

R:1554–1583,1640–1645,2887–2948,4448; `oci/swarm_pipeline/schema.py:1516–1517,1566–1576,1627–1655`.

#### Required correction

Use one shared state-validation contract at production, loading and adjudication. Verify:

- Exact S2 CATE equality to ATE.
- State-specific context CATE dispersion.
- State-specific abstention reasons.
- Absence of contradictory validation errors and state issues.
- Required context and query error fields.
- Agreement of saved numerical evidence with independently reconstructed values at the appropriate numerical tolerance.
- The query-ATE coherence predicate from the registered formula.

Where the score-only record lacks the arrays needed for independent context reconstruction, preserve authenticated evidence sufficient to perform that check.

---

### 6.3 P1-05 — Manski, wall, support and coverage reconciliation

**Disposition — PARTIAL**

#### Audit #1c reproductions

| Perturbation | Dev | Strict |
|---|---|---|
| Untouched bounded-trap Manski coverage | 16/16 | 32/32 |
| Summary `[a,a+0.25]`, raw `[a+1e-10,a+0.25]` | 15/16, Gate 4 fails | 31/32, Gate 4 fails |
| Same disagreement at \(10^{-14}\) | 15/16, Gate 4 fails | 31/32, Gate 4 fails |
| Deleted raw Manski CI | 15/16, Gate 4 fails | 31/32, Gate 4 fails |
| Inconsistent wall-summary endpoints | `11101` | `11101` |
| Nonfinite wall-summary CI endpoints | `11101` | `11101` |
| Nonboolean support-mask element | `11101` | `11101` |
| Wrong support-mask length | `11101` | `11101` |
| Released `[80,90]` intervals with stale coverage true | `00000` | `00000` |

The released-interval reproduction yielded exactly **0.0** Gate 1 overall coverage and **0.0** Gate 5 F2 MNAR coverage on both profiles.

The repaired near-boundary containment check correctly detects raw-versus-summary disagreement even when endpoint discrepancies fall below the scalar closeness tolerance.

#### Residual failure A — Query dimensions remain self-declared

I replaced every synthetic structural wall's two masks with:

```python
record["n_q"] = 2
record["arrays"]["query_structural_supported"] = [False, True]
record["arrays"]["unsupported_query_mask"] = [True, False]
```

The fixture's original query dimension was 40. I also supplied explicit law objects independently declaring that original dimension.

Both profiles returned `11111` and `promotion_eligible=True`. The within-wall unsupported-recall criterion passed.

R:4938–4955 binds the arrays to the record's own `n_q`. It does not compare that quantity to the independently expected study dimension.

This allows simultaneous alteration of prediction masks, oracle masks and their purported denominator.

#### Residual failure B — Contradictory absent-CI evidence

On one bounded trap, I set:

```python
manski_ci_eval["present"] = False
manski_ci_eval["covers_ate_pop"] = False
manski_ci_eval["ci"] = [999.0, -999.0]
```

I retained the valid raw CI evidence.

The record received a coverage miss, but `manski_wall_evidence_consistent=True` survived. Both profiles still returned `11111` and promotion eligibility, with coverage of 15/16 and 31/32 respectively.

R:3192–3196 returns early for a negative presence flag before reconciling the remaining summary and raw evidence.

#### Residual failure C — Incomplete wall-summary validation

Each of the following independently accepted positive infinity on one wall record:

- `wall_eval.w_star`
- `wall_eval.w_manski`
- `wall_eval.err_l_norm`
- `wall_eval.err_u_norm`

All eight profile-specific tests returned `11111` and promotion eligibility.

The underlying wall calculations may still be valid. The reported summaries contain incompatible or nonfinite evidence.

R:3294–3319 compares only a subset of the emitted numerical summary.

#### Required correction

Bind query dimensions and oracle masks to regenerated studies or independently authenticated evidence. Reconcile summary presence with raw interval presence before awarding consistency. Validate every emitted wall numerical field, including endpoint-error summaries and oracle widths.

---

### 6.4 P1-06 — Authenticated full and prefix study identity

**Disposition — PARTIAL**

#### Standalone scoring

Substituting an arbitrary valid-format, distinct 64-hex prefix digest now produces:

| Profile | Gate result | Promotion |
|---|---|---|
| Dev | `11110` | No |
| Strict | `11110` | No |

The independent checks also confirm the retained exact prediction-array, ATE, length and boolean-mask protections.

All **12/12** eligible in-memory production-study prefix digests differed from their corresponding full-study digests.

#### Synthetic archive verification

I constructed a three-variant archive containing a separately serialized prefix prediction and a genuine digest computed from the prescribed synthetic prefix study. The archive retained its external claim, ledger and completed receipt.

| Archive condition | Structural verification | Full rescore |
|---|---|---|
| Intact prescribed prefix | PASS, 3 validated and 0 scored | PASS, 3 validated and 3 scored |
| Changed prefix NPZ bytes | REJECT | REJECT |
| Missing prefix NPZ | REJECT | REJECT |
| Internally consistent substitute prefix study identity | Accepted structurally | REJECT |

The distinction in the final row is appropriate to the stronger oracle reconstruction available during full rescore. Structural verification establishes internal artifact consistency. It cannot independently establish the prescribed underlying study from the prefix artifact alone.

S:3253–3353,4156–4174,4441–4493.

#### Residual standalone trust-boundary failure

The new `expected_prefix_study_digests` argument takes precedence over independently recoverable law evidence.

I repeated the original substituted-prefix reproduction, supplying the same fabricated digest through that expected-digest mapping.

Both profiles returned `11111` and `promotion_eligible=True`.

The same behavior occurs for a substituted control-study digest through `expected_study_digests`.

R:3546–3570 validates these supplied maps for hexadecimal format and skips canonical recovery for already-populated keys. It does not reconcile the supplied values with the independently available authority.

This is an API-level trust-boundary issue. The ordinary production scoring call does not supply these overrides, and I confirmed that its default behavior rejects the original mutation.

Separately, setting submitted `max_pred_diff` and `max_cate_diff` to 1.0 while retaining exact underlying equality still yielded `11111`. The scorer correctly recomputes zero drift from the arrays but leaves the contradictory saved summary unchecked.

Although `_compute_checkpoint_config_sha256` accepts a prefix digest parameter at R:764–800, the producer and checkpoint verifier omit that parameter from their calls at R:1993–2008,2224–2237 and S:1523–1536.

#### Required correction

When canonical recovery is available, require supplied expectations to match it. If external expected-digest maps are necessary, authenticate their origin and prevent unauthenticated overrides from generating promotion-eligible results.

Bind applicable prefix identities into checkpoint commitments consistently across production, loading and verification. Reconcile stored drift summaries with the exact values derived from paired predictions.

---

### 6.5 P1-07 — Exclusive verification accounting

**Disposition — PARTIAL**

#### Repaired Audit #1c exception cases

| Synthetic case | Expected | Attempted | Scored | Failed | Missing | Archive-level failure |
|---|---:|---:|---:|---:|---:|---|
| Late final-job oracle mismatch | 3 | 3 | 2 | 1 | 0 | No |
| Final aggregate scorecard mismatch | 3 | 3 | 3 | 0 | 0 | Yes |
| Nine-job archive, submitted `n_errors=2` | 9 | 9 | 0 | 9 | 0 | Yes |
| Nine-job archive, submitted `n_jobs_expected=999` | 9 | 9 | 0 | 9 | 0 | Yes |
| Nine-job archive, both invalid claims | 9 | 9 | 0 | 9 | 0 | Yes |

The original `3 scored + 1 failed` and `11 attempted out of 9` failures are repaired.

The submitted expected count is recorded separately when the caller supplies the authoritative roster.

Standalone `execution_n_errors=999` on intact passing fixtures raises `ValueError` on both profiles.

S:3386–3490,3550–3590,3741–3762,4509–4525; R:3830–3877.

#### Residual failure A — Subgroup and total accounting disagree

Remove one factual candidate record and supply `execution_n_errors=1`.

Both profiles report:

| Field | Reported value |
|---|---:|
| `n_factual_missing` | 1 |
| `n_factual_execution_errors` | 0 |
| `n_jobs_missing` | 0 |
| `n_jobs_execution_errors` | 1 |

The corresponding ablation-record construction produces the same disagreement between `n_ablation_missing` and total missing.

R:3844–3851 reclassifies uncheckpointed failures in the totals. R:5587–5625 continues to report the original subgroup lists.

The overall gate fails, which is correct. The exported job partition is internally inconsistent.

#### Residual failure B — Untrusted metadata and exception handling

On a nine-job archive, submitted `n_errors=999` was rejected, but the exception accounting still reported `n_errors=999` alongside nine attempted and nine failed.

There is already a separate `submitted_run_meta_n_errors` field. The authoritative accounting field should contain an independently defensible quantity.

When the caller explicitly suppresses the expected-total pin with `expected_total_jobs=None`, alongside no expected-job-key roster, invalid submitted metadata can again become the expected count. I observed **999 expected, 9 attempted and 990 missing**.

This latter case requires an explicit API override. The normal pinned default retains its authoritative expected total.

Finally, malformed job JSON containing a top-level list produced an uncaught `AttributeError` during an unanchored synthetic structural verification. The exception did not carry structured accounting.

S:3444–3490 wraps `ValueError`. S:3932–3940 assumes a mapping before accessing job fields.

#### R9-13 regression

Default verification remained read-only. The requested tests and independent archive snapshots confirmed that verification did not alter the input archives.

#### Required correction

Derive subgroup and total counts from one exclusive per-job state representation. Represent unallocated execution errors explicitly when their job identity is unknown. Keep submitted metadata separate from authoritative counts. Validate JSON object shapes before field access and provide structured failure accounting across malformed-input exceptions.

---

### 6.6 P1-08 — Mandatory canonical provenance and score-only authentication

**Disposition — PARTIAL**

#### Audit #1c residual reproductions

| Mutation | Dev | Strict |
|---|---|---|
| Uniform omission of `suite` | Rejected | Rejected |
| Uniform omission of `seed` | Rejected | Rejected |
| Uniform omission of `overrides` | Rejected | Rejected |
| Uniform omission of manifest digest | Rejected | Rejected |
| Uniform omission of estimator-config digest | Rejected | Rejected |
| Uniform omission of estimator-tree identity | Rejected | Rejected |
| Uniform omission of checkpoint digest | Rejected | Rejected |
| Omitted non-capture candidate factual digest | Rejected | Rejected |
| Omitted V35 or R9 input digests | Rejected | Rejected |
| Substituted numerical-control input digest with rebuilt checkpoint | Rejected | Rejected |
| Different candidate and baseline manifest digests | Rejected | Rejected |

The mandatory canonical record-field checks are materially improved.

#### Jobs-manifest verification

I wrote synthetic job directories and their manifests under the isolated temporary audit directory. All 104 development candidate records and all 208 strict-profile candidate records loaded successfully before tampering.

| Jobs-manifest perturbation | Dev | Strict |
|---|---|---|
| Remove one committed file entry | Rejected | Rejected |
| Change aggregate digest | Rejected | Rejected |
| Change committed per-job metadata | Rejected | Rejected |
| Alter job bytes with original manifest retained | Rejected | Rejected |
| Remove entire `jobs` metadata map | **Loaded** | **Loaded** |
| Remove entire jobs manifest following job mutation | **Loaded** | **Loaded** |
| Rebuild jobs manifest while retaining stale `run_meta` aggregate | **Loaded** | **Loaded** |

I then carried the relevant cases through `compute_dev_scorecard()` under the controlled synthetic law provider.

| Disk-based scoring construction | Dev | Strict | Promotion |
|---|---|---|---|
| Original directory | `11111` | `11111` | Yes |
| Changed job with original manifest | Rejected | Rejected | No |
| Changed job after removing manifest | **`11111`** | **`11111`** | **Yes** |
| Changed job with rebuilt manifest and stale run-metadata aggregate | **`11111`** | **`11111`** | **Yes** |
| Copied numerical baseline with representation-only alteration | **`11111`** | **`11111`** | **Yes** |

R:2244–2252 explicitly returns when the jobs manifest is absent. R:2271–2289 treats the per-job metadata map as optional.

R:6975–6994 writes `jobs_manifest_sha256` into run metadata. R:5809–5837 and R:6998–7025 do not require the corresponding aggregate commitment to match during score-only adjudication.

#### Further residual candidate-provenance failures

Both profiles also retained promotion eligibility after:

- Replacing the candidate's estimator-tree identifier throughout and rebuilding checkpoint digests.
- Using the actual M1d candidate execution HEAD with an incorrect uniform estimator-tree identifier and matching synthetic Gate 6 commit evidence.
- Replacing the uniform candidate estimator-configuration digest and rebuilding checkpoint digests.
- Supplying a uniform arbitrary manifest digest across all roles through the explicit-laws API without an independently expected manifest.
- Supplying the substituted numerical-control digest through the unchecked expected-digest override.

The explicit-laws API and synthetic Gate 6 evidence isolate these reproducible scorer-level failures. They do not represent an actual candidate run.

#### Required correction

1. Require the jobs manifest for completed production score-only directories.
2. Require its complete per-job metadata map and verify every mandatory field.
3. Check the aggregate against an independently retained commitment, including the recorded run-metadata digest.
4. Authenticate candidate execution-tree identity and algorithmic configuration independently of mutable job claims.
5. Bind explicit-law scoring to a trusted manifest identity.
6. Restrict expected-input overrides to authenticated sources.

A newly generated manifest can demonstrate present internal consistency. Independent original execution evidence is needed to demonstrate custody.

---

## 7. M1b-03 — Crash-safe interruption recovery

**Disposition — PARTIAL, MANDATORY CORRECTION**

### 7.1 Independent fault-injection method

I used isolated synthetic archives and actual child-process termination during durable writes.

The interruption points were:

- Immediately after temporary-file `fsync`.
- Immediately after `os.replace`.
- Immediately after directory `fsync`.

Each point was exercised for the external ledger head, external claim and local mirror.

The crashed child exited without running ordinary cleanup handlers. The subsequent acquisition encountered a genuinely dead prior owner.

Every successful recovery was followed by:

1. Immediate persisted nonce-history validation.
2. External-claim and mirror equality validation.
3. Synthetic three-variant archive completion.
4. `verify_sealed_run(recompute_scorecard=False)`.
5. `verify_sealed_run(recompute_scorecard=True)` with independent synthetic oracle and rescore fixtures.
6. Read-only archive snapshot comparison.

The mock hooks do not confer authoritative production sealed verification.

### 7.2 All nine requested single-interruption boundaries

The triplets give history lengths in ledger-head, claim and mirror order. They disclose no nonce values.

| Interruption point | Persisted lengths | Recovery | Completion | Structural | Full |
|---|---|---|---|---|---|
| Head temporary file fsynced | `1/1/1` | PASS | PASS | PASS | PASS |
| Head replaced | `2/1/1` | PASS | PASS | PASS | PASS |
| Head directory fsynced | `2/1/1` | PASS | PASS | PASS | PASS |
| Claim temporary file fsynced | `2/1/1` | PASS | PASS | PASS | PASS |
| Claim replaced | `2/2/1` | PASS | PASS | PASS | PASS |
| Claim directory fsynced | `2/2/1` | PASS | PASS | PASS | PASS |
| Mirror temporary file fsynced | `2/2/1` | PASS | PASS | PASS | PASS |
| Mirror replaced | `2/2/2` | PASS | PASS | PASS | PASS |
| Mirror directory fsynced | `2/2/2` | PASS | PASS | PASS | PASS |

**Result — 9/9 completed archives, 18/18 verification invocations passed.**

The original head-only replacement failure has been repaired.

### 7.3 All nine requested ordered two-interruption pairs

Each PASS includes completed synthetic archive verification in both modes.

| First interruption | Second after head | Second after claim | Second after mirror |
|---|---|---|---|
| After head | PASS | PASS | PASS |
| After claim | PASS | PASS | PASS |
| After mirror | PASS | PASS | PASS |

**Result — 9/9 completed archives, 18/18 verification invocations passed.**

The pending nonce is idempotently adopted. The lagging mirror is repaired before the following turnover. The newly persisted history validates successfully.

S:2454–2503,2804–2886; K:2343–2435.

### 7.4 Negative custody checks

I separately applied six invalid ledger-head conditions during resume and both completed verification modes.

| Invalid condition | Resume | Structural | Full |
|---|---|---|---|
| Unrelated nonce | REJECT | REJECT | REJECT |
| Greater-than-one nonce jump | REJECT | REJECT | REJECT |
| Contradictory progress-chain anchor | REJECT | REJECT | REJECT |
| Unknown additional field | REJECT | REJECT | REJECT |
| Canonical timestamp predating the claim | REJECT | REJECT | REJECT |
| Invalid timestamp | REJECT | REJECT | REJECT |

**18/18 negative checks failed closed.**

S:1875–1900,2234–2283,2381–2503,3044–3251.

The previously closed ledger-metadata item remains closed.

### 7.5 New failure — Interruption during prior job progress followed by interrupted recovery

The requested nine ordered resume pairs begin from synchronized completed-job progress anchors.

A real worker can also crash while recording a completed job.

I exercised an additional matrix beginning with a real synthetic serialized prediction, completed job JSON, individual commitment and durable ledger append.

The first interruption occurred during the job's progress update. The second, when present, occurred during the following resume's nonce turnover.

Every successfully recovered handle was carried through completion and both verification modes, reusing the existing committed job.

| First interruption during completed-job recording | Uninterrupted resume | Resume interrupted after head | Resume interrupted after claim | Resume interrupted after mirror |
|---|---|---|---|---|
| After durable ledger append, before head update | PASS | **FAIL** | **FAIL** | PASS |
| After progress head replacement | PASS | **FAIL** | **FAIL** | PASS |
| After progress claim replacement | PASS | **FAIL** | **FAIL** | PASS |
| After progress mirror replacement | PASS | PASS | PASS | PASS |

**Result — 10/16 PASS, 6/16 FAIL.**

The ten successful archives completed and passed all 20 associated verification invocations. The six failures stopped at the next acquisition with a nonce-history disagreement.

Across the requested and expanded matrices, **28 synthetic archives** reached successful completion and passed **56 structural/full verification invocations**.

### 7.6 Exact causal defect

The completed-job writer persists progress in this sequence at S:2207–2231:

1. Durable external ledger append.
2. Ledger-head replacement.
3. External-claim replacement.
4. Local-mirror replacement.

An interruption after any of the first three steps can leave one or more progress watermarks behind the latest valid ledger entry.

The initial resume authenticates that outstanding completed job and resolves the highest valid progress state.

During the following turnover, however, the implementation writes the new nonce and advanced progress together.

One reproducible persisted condition is:

| Artifact | Completed-job count | Nonce-history length |
|---|---:|---:|
| Ledger head | 1 | 2 |
| External claim | 0 | 1 |
| Local mirror | 0 | 1 |

Another reproducible condition is:

| Artifact | Completed-job count | Nonce-history length |
|---|---:|---:|
| Ledger head | 1 | 2 |
| External claim | 1 | 2 |
| Local mirror | 0 | 1 |

The history relationships correspond to legitimate interrupted turnovers. The progress relationships also correspond to legitimate previously interrupted job commits.

S:2458–2495 requires equality of the three progress anchors when recognizing a pending or lagging nonce transition.

The combined state fails that equality requirement, and the next resume rejects the archive.

The completed job remains present in the authenticated ledger. The failure is a loss of recoverability for legitimate work.

### 7.7 Required correction

Before starting a fresh nonce turnover:

1. Authenticate any outstanding permitted ledger tail and all committed job artifacts.
2. Bring every progress anchor to the verified watermark while preserving the existing nonce history.
3. Make that progress reconciliation independently restartable.
4. Only then begin the next nonce transition, or use an authenticated journal explicitly describing the combined transition.
5. Preserve rejection of unrelated nonces, invalid progress anchors and excess unanchored tails.
6. Add all 16 expanded cases to the regression suite, including completed verification in both modes.

The initial M1c nonce-history defect is repaired. Crash safety across the complete durable job lifecycle remains incomplete.

**M1b-03 remains PARTIAL.**

---

## 8. P2-03 — Documentation, comment and helper synchronization

**Disposition — CLOSED**

All five locations cited by Audit #1c have been corrected.

| Audit #1c location | M1d location | Verification |
|---|---|---|
| D:2332 | D:2337 | Canonical-SI recovery threshold synchronized to 0.80 |
| D:2345 | D:2350 | `_ratio_6lock` helper name synchronized |
| D:2373 | D:2378 | Binary learnability threshold synchronized to 0.80 |
| D:2809 | D:2813–2814 | Correct explanation of hidden-variable reflection and whole-visit evenness |
| T:10 | T:10–11 | Test-module description corrected to six-lock smooth even wave |

The population versus finite-draw scope of the signed-leading-character diagnostic is now explicitly recognized.

The separate mathematical precision defects introduced in the wider four-component contract are covered under P0-01.

No remaining instance of the obsolete seven-lock helper or the cited whole-visit antisymmetry claim was detected in the revised generator.

---

## 9. Regression verification of previously closed findings

### 9.1 Audit #1 closures

| Previously closed ID | Independent M1d result |
|---|---|
| **P0-02** | **CLOSED retained.** All 72 transformed numeric controls preserve study identity and measurement localization. D:3587–3748; P:75–78. |
| **P1-01** | **CLOSED retained.** 117/117 scientific top-level declarations directly registered, excluding `__all__`. All 31 pipeline files pass AST scanning with zero violations. A:183–216,2960–2985; T:2201–2245. |
| **P1-02** | **CLOSED retained.** 290,880/290,880 complete production parser recognitions and canonical-value reconciliation checks passed. T:1356–1422. |
| **P1-09** | **CLOSED retained.** No attributable sealed-specific disclosure detected in the scoped public-material scan. All 36 rendered numeric draws have empty context/query four-gram intersections. T:624–646. |
| **P1-10** | **CLOSED retained.** All four strict v2 golden payloads reproduced byte-for-byte against the independent reference encoder and frozen SHA-256 vectors. P:41; `tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`. |
| **P2-01** | **CLOSED retained.** Eight additional malformed timestamp cases rejected, alongside the requested timestamp test suite. S:187–194,360–390; K:763–803. |
| **P2-02** | **CLOSED retained.** Independent normalized RMST query-range and context-range cases each returned degenerate true and undefined slope as required. R:1070–1173; J:1522–1542. |
| **P2-04** | **CLOSED retained.** Each suite retains 28 structurally identified and 25 operationally ATE-feasible laws. Matched blinded support verified for 8/8 non-tiny traps. P:46,65; T:399–435. |

### 9.2 Additional Audit #1c closures

| Previously closed item | M1d result |
|---|---|
| **M1b-01** | **CLOSED retained.** Analytic smoothness, numerical cutoff and registered mapped-join checks pass. |
| **M1b-02** | **CLOSED retained.** Complete nine-probe authentication, repeated normalization, JSON reload and contradictory-attestation rejection remain covered and passing. R:5556–5576,6141–6425,6509–6717; J:2137–2258. |
| **P2 control wording** | **CLOSED retained.** P:77 accurately distinguishes literal runtime blinding from punctuation-retaining mathematical ablation. |
| **P2 ledger metadata** | **CLOSED retained.** Invalid metadata, timestamps and progress-chain evidence failed closed in independent resume and completed-verification tests. |

### 9.3 Firewall, production default and permanent retirements

| Check | Result |
|---|---|
| Direct scientific identifier registration | **117/117** |
| Production pipeline files scanned | **31/31** |
| AST violations | **0** |
| Active/new pipeline modules free of `np.empty(` | **26/26** |
| Retired generator SHA-256 commitments | **10/10 matched** |
| Legacy retired-suite execution guards | **10/10 rejected** |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Frozen v2 golden payloads | **4/4 bit-exact** |
| Archival-to-M1d estimator-tree diff | **0 bytes** |
| V35 default configuration | Frozen digest reproduced |
| Frozen R9 default configuration | Frozen digest reproduced |

L:61–86,1300–1335; A:2960–2985; `oci/swarm_pipeline/unified_v3.py:20107–20258`.

The legacy guard checks invoked the retirement predicates with empty law rosters. No retired estimator execution occurred.

### 9.4 Probe-6 and tokenizer custody

| Commitment | Recomputed SHA-256 | Result |
|---|---|---|
| Frozen V35 Probe-6 record | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` | MATCH |
| Frozen raw Probe-6 source | `45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f` | MATCH |
| Raw tokenizer JSON | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` | MATCH |
| Combined tokenizer bundle | `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` | MATCH |
| Encoder weights | `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd` | MATCH |

A:4210–4235,4328–4358; S:96–106,417–425,514–526; K:679–758.

The separate raw-tokenizer and bundle commitments remain correctly distinguished.

### 9.5 Public-material secrecy scan

I examined the 11 changed public artifacts in the M1c-to-M1d delta and all 16 changed public artifacts since the archival HEAD, excluding the protected generator source from the public-artifact count.

The extended scan covered 969 tracked source and text files within the relevant directories, with prohibited materials excluded.

Checks included high-specificity protected literals, split-dependent configuration inventories, generated language components, code inventories, and contextual review of generic vocabulary and identifier coincidences.

| Check | Result |
|---|---:|
| Attributable protected disclosures in the M1d public delta | **0** |
| Attributable protected disclosures in the broader changed public set | **0** |
| Protected generated-language four-gram intersections in changed public artifacts | **0** |
| Rendered numeric context/query four-gram intersections | **0 across 36/36 draws** |
| Sealed-specific disclosures in this audit report | **0** |

These results constitute scoped negative evidence. They do not establish exhaustive semantic disjointness across every historical artifact.

### 9.6 Sealed dry-run plan

`run_r10_sealed_eval.py --dry-run-plan` completed successfully.

| Check | Result |
|---|---|
| Planned job count | 768 |
| Working tree | Clean |
| Estimator-tree identity | Matches archival tree |
| Tokenizer and weights commitments | Match |
| Frozen-estimator authorization | **False, correctly unpinned** |
| Production execution | None |
| Production claim creation | None |

S:5354–5387.

The pending M3 freeze remains an effective launch constraint. This audit grants no unseal authority.

---

## 10. Consolidated open severity register

### P0 — Two release blockers

| ID | Residual defect | Required remediation before unlock |
|---|---|---|
| **P0-01** | The four-component contract incorrectly equates feature-column omission with physical-information omission. Its bijection and significant-figure claims require correction. A two-column interaction retains population \(r^2\) up to 0.131243. | Define precise invariant information classes, correct recoverability and quantization terminology, classify the additional interactions, expand the non-fitting battery and recommit. |
| **P0-03** | Copied predictions pass through JSON numerical representation changes or unrelated metadata. An execution tree object passes as a commit. Oracle and execution identity authentication remain incomplete. | Require genuine commit and implementation attestations, authenticated oracle targets, canonical prediction representation, independently established execution evidence and complete sealed provenance comparison. |

### P1 — Seven mandatory corrections

| ID | Residual defect | Required remediation |
|---|---|---|
| **P1-03** | Infinite or fabricated F4 denominator and incomplete applicable numerical evidence can earn promotion. | Validate all applicable scalars and underlying authority, including F4 denominators, arm calibration and dispersion. |
| **P1-04** | S2 equality, S3 opening, abstention reasons and submitted error reconciliation remain incomplete. | Apply the complete strict state contract at production, loading and scoring. |
| **P1-05** | Self-declared support dimensions, contradictory absent-CI evidence and nonfinite wall summaries survive. | Bind dimensions and masks to canonical study evidence and exhaustively reconcile wall and interval summaries. |
| **P1-06** | Unauthenticated caller expectations can replace independently recoverable prefix identities. Prefix summary and checkpoint binding remain incomplete. | Authenticate external expectations, reconcile canonical recovery and bind prefix evidence consistently. |
| **P1-07** | Subgroup accounting contradicts totals, invalid metadata can populate authoritative fields, and malformed records can escape structured exceptions. | Use one exclusive job partition and separate untrusted submitted values from authenticated accounting. |
| **P1-08** | Manifest omission or regeneration defeats score-only custody. Candidate identity remains incompletely authenticated. | Require complete manifests, independent aggregate commitments, candidate implementation/configuration authentication and canonical study expectations. |
| **M1b-03** | Six reachable progress-plus-turnover interruption sequences leave recovery blocked. | Reconcile outstanding ledger progress durably before nonce turnover or journal the combined transition. Verify all expanded sequences through completion and both verification modes. |

### P2 — None

All five original documentation, comment and helper-name synchronization corrections are verified.

---

## 11. Required acceptance evidence for the next remediation pin

A subsequent re-audit should demonstrate the following before development unlock.

1. **Scientific boundary**
   - Precisely defined proper-subset information classes.
   - Corrected recoverability, quantization and finite-sample terminology.
   - Registered signed-raw-gap and retained-column interaction diagnostics.
   - Recomputed applicable scientific and artifact commitments.

2. **Baseline and candidate authentication**
   - Rejection of numerically identical copies despite serialization differences.
   - Rejection of unrelated released-state metadata as evidence of independence.
   - Rejection of noncommit execution identifiers.
   - Independent authentication of oracle summaries, configuration and implementation identity.

3. **Adjudication**
   - Complete numerical, strict-state and coverage predicates on both threshold profiles.
   - Rejection of jointly shortened masks and altered declared dimensions.
   - Rejection of fabricated F4 normalization evidence.
   - Authenticated full and prefix study expectations.

4. **Score-only custody and accounting**
   - Mandatory jobs-manifest reconciliation against retained commitments.
   - Conserved subgroup and total accounting.
   - Structured failures for malformed archive content.
   - No adoption of untrusted metadata as authoritative accounting.

5. **Interruption recovery**
   - Retain the passing nine single-boundary and nine ordered resume-pair cases.
   - Pass all 16 additional progress/turnover scenarios.
   - Complete every recovered archive and pass both verification modes.
   - Preserve all negative nonce, ledger and metadata checks.

6. **Governance**
   - Clean tracked remediation commit.
   - Zero unauthorized estimator executions.
   - Preserved archival estimator and retirement commitments.
   - Independent re-audit of the corrected pin.

---

## 12. Final independent disposition

M1d materially improves the adjudicator, provenance requirements, numerical sentinels and interrupted nonce recovery. Its submitted commitments are authentic, and its requested regression suite passes in full.

The remaining defects are independently reproducible.

The most decisive promotion failure requires **no numerical prediction change whatsoever**. A copied baseline with one floating-point endpoint represented as an equivalent integer earns promotion under both threshold profiles.

The residual scientific-contract overclaims and six additional unrecoverable interruption sequences independently reinforce the hold.

No fitted numeric recovery performance, fitted treatment-effect accuracy, candidate superiority, exhaustive historical regression pass or production sealed performance is certified by this audit.

**Final Gate 1d verdict — BLOCK.**

| Authorization | Disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[VETO/HOLD: R10_DEV_UNLOCK]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE** |

**Outstanding severity count — 2 P0, 7 P1, 0 P2.**

**Final execution integrity — clean pinned HEAD, zero repository changes, zero estimator fits, zero sealed disclosures, temporary audit cache removed.**