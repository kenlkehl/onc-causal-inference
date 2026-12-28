# Astra — Round 10 Audit #1b: Milestone 1b Remediation & Re-Audit

**Independent scientific, statistical and custody audit · 27 December 2026**

## Executive Gate 1b Verdict

**BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**[R10_M1_LOCK] withheld. [VETO/HOLD: R10_SEALED_UNSEAL] remains strictly active.** No development or sealed execution is authorized.

Two release blockers survived remediation. A template-free interaction retained substantial oracle signal on **36/36** numeric draws without converting measurements. On both scoring profiles, two invalid baseline maps could still earn **PASS on all five gates**. All submitted commitments matched, and all 58 requested tests passed.

Of the 18 original findings, **8 are closed, 8 partially remediated and 2 open**. The severity register groups related failures into **2 P0, 9 P1 and 3 P2** items, including new regressions. Partial closure leaves the affected gate blocked.

## Execution integrity

| Check | Observed |
|---|---|
| Read-only target | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD, before and after | `9b6d52c02263fd655e820bffb52d8bca76ba2878` |
| Audit #1 ancestor | `9c331f9aceb76ba290182b8000a8b000eab413cf` confirmed |
| Archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival HEAD to M1b, `git diff … -- oci` | **0 bytes** |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted | **0 / 0 / 0** |
| Interpreter | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits / production sealed runs / production claims | **0 / 0 / 0** |
| Prohibited prose-suite access / sealed-specific disclosures | **0 / 0** |
| External cache and synthetic archives | `/tmp/pytest_astra_r10_m1b` removed, absence verified |

I read `docs/swarm/round10/astra_audit_01_m1.md` and reviewed the 15-file remediation diff. I used in-memory study generation, deterministic diagnostics, population calculations and synthetic scoring and archive fixtures. I ran both requested suites with `-o cache_dir=/tmp/pytest_astra_r10_m1b`, then all **34/34** test functions separately with `-k`, including parameter groups. The dry-run plan reported 768 jobs and a clean tree. Frozen provenance correctly remained false with `PENDING_M3_FREEZE_COMMIT` (S:87–107,4774–4803).

## Commitments and citation key

All **10/10** complete file digests matched. The prefixes identify the files used in line citations throughout this report.

| Ref | Repository-relative file | SHA-256 prefix |
|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `4abcf5a1ac7f` |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4` |
| P | `docs/swarm/round10/protocol_r10.md` | `2d304e36f436` |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `d397fb636776` |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `c1040689d546` |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `be6c1cb47edd` |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `0615701dd92e` |
| J | `tests/test_r10_adjudicator.py` | `68ef4e685a4c` |
| K | `tests/test_r10_sealed_runner.py` | `79ff1722c6bd` |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab` |

Both live manifests matched, bringing the submitted total to **12/12**. Both vocabulary commitments also matched (D:4252–4303, M:25–30).

| Live manifest | Recomputed SHA-256 |
|---|---|
| Development | `d1d1e7ffe11306df6c4eb359ac775cd3f485fa9a6a035a15cf173ad1c179492a` |
| Sealed | `dd7f90830f6396ce5a5ac211b043c82758f703b03cc534d01f6393204604e1de` |

## Complete remediation disposition matrix

| Audit #1 | Disposition | Independent evidence at the pin |
|---|---|---|
| P0-01 | **OPEN** | Original context diagnostics now pass. A first-character and punctuation interaction exceeded 0.05 on 36/36 draws. Three registered additive features together retained up to 0.92545 squared correlation. D:2266–2280,2314–2363, T:879–940,1243–1280, P:45, M:64. |
| P0-02 | **CLOSED** | 72/72 controls kept factual IDs, every nonmeasurement field, units and distractors. All six patient literals per history became `0.00` under blinding. Randomized multisets matched within every site, visit, role and unit pool. Both runners pass the transformed study separately from job labels. D:3574–3586,3626–3635,3679–3735, R:617–636,1758–1815, S:700–723,1221–1227,1343–1350. |
| P0-03 | **OPEN** | Both profile counts enforced. Missing V35 evidence leaves Gate 4 green. Invalid abstentions and relabeled baselines still allow 5/5 PASS on both profiles. R:2057–2081,2356–2398,2493–2523,3452–3462, S:4067,4646. |
| P1-01 | **CLOSED** | 117/117 scientific declarations registered directly, including `SplitType` and `_LAWS_BY_ID`. The 118th binding is export metadata `__all__`, explicitly excluded by T. Zero source violations across 31 files. A:183,216,371,386,2960, T:1842–1858, D:82,1438. |
| P1-02 | **CLOSED** | 290,880/290,880 complete spans, recognized units and correct values after reconciling parser and generator base units. Maximum relative discrepancy 3.34 × 10⁻¹⁶ or less. T checks masking and recognized metadata, but lacks the independent numeric equality assertion. T:1214–1244, `oci/swarm_pipeline/neural_numeric.py:149–204,735–751`. |
| P1-03 | **PARTIAL** | All 128 required-field mutations rejected across all gates. Additional nonfinite release fields and arrays pass. R:1436–1465,1950–2000,2024–2047,2111–2128, P:91. |
| P1-04 | **PARTIAL** | Both profiles reject incoherent controls and trap releases when `hard_coherence_ok=False`. An explicit failed domain check alongside a stale true summary still passes Gate 3. R:1457–1463,2915–2931,3104, P:90. |
| P1-05 | **PARTIAL** | Missing record or S1 state yielded Manski / stratified hits of 15/16 and 7/8 on dev, 31/32 and 15/16 on strict. Invalid truthy coverage values receive credit. R:2194–2216,3328–3365, P:129. |
| P1-06 | **PARTIAL** | All five single-field drifts, missing pair and missing prefix digest rejected in both profiles. Missing ATE, both CATE arrays absent, and inconsistent full digest accepted. S:1383–1416,3896–3945, R:361–396,399–491,494–586,3554–3596. |
| P1-07 | **PARTIAL** | Structural verification counted 9 validated and 0 scored. A paired synthetic rescore counted 3 and 3. Standalone scoring can report more jobs scored than committed. R:2439–2484,3998–4054, S:3084–3087,3239–3251,4179–4188. |
| P1-08 | **PARTIAL** | All six requested identity changes prevented cache reuse. Duplicate file keys rejected. Mixed seed, suite, substituted input digest and inconsistent embedded key passed scoring. R:589–615,1765–1807,1934–1948,2363–2398. |
| P1-09 | **CLOSED** | No attributable sealed-specific disclosure found in the 13-file public scan. Initializer absent, former split-dependent assertions replaced. Zero word and whitespace four-gram intersections over all 36 draws, including concatenated histories. P:76–78, D:3649–3653, T:616–635,1574,1652–1682. |
| P1-10 | **CLOSED** | M1 scope corrected. All four strict v2 payloads matched independent byte encodings and frozen digests. Exact joint clipped-IPW feasibility and tighter width tolerance remain M2/M3 requirements. P:41, `oci/swarm_pipeline/schema.py:1371,3343–3399,3949`, `tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`. |
| P2-01 | **CLOSED** | 8/8 additional malformed UTC cases rejected, covering LF, CRLF, both Unicode digit classes, minute overflow, space, naive time and non-UTC offset. S:152–164,329–353, K:759–798. |
| P2-02 | **CLOSED** | Synthetic H=1000, scale=1, variable truth. Query range and context range of 8 × 10⁻⁸ tested separately. Both produced degenerate=true and NaN slope. R:878–945,1515–1520, J:1220–1241. |
| P2-03 | **PARTIAL** | Reversal precision and the tested discrete residual bound hold. Global smoothness and joint additive-feature immunity fail. M:64,67, P:45–46, D:2341–2362,2664–2703. |
| P2-04 | **CLOSED** | Each split has 28 structurally identified and 25 operationally ATE-feasible laws. Matched support holds for 8/8 non-tiny traps. Intended encounter lag is explicit. P:46,58,65, M:49,67, T:422–435. |
| P2-05 | **PARTIAL** | Three-note concatenation and deduplication present. Zero PEHE accepted. Promotion evidence can be asserted without probes at the scoring API and is lost on normalized reload. T:665–674,681–689,712–726, D:2960–2981, R:3986–4010,4535–4552,4770–4773,5052–5076. |

## Scientific verification

### Population and oracle checks

I recomputed 42/42 census summaries from population masses and arm moments, including overlap, influence-function variance and Robinson signal where defined. All 30 development rows and **510/510 cells** matched the displayed precision. Both sharp bound families reversed exactly on 4/4 laws apiece. Manski reversal was bit-exact on 26/31 and within 5.69 × 10⁻¹⁴ on all 31. Independent endpoint cross-products agreed within 1.14 × 10⁻¹³ (D:2596–2778, M:79–110).

For each of the six changed numeric laws I independently sampled 250,000 rows, using the published response functions. Maximum absolute ATE discrepancy was 1.671 MC standard errors or less. Maximum discrepancies in normalized CATE SD, normalized naive bias and overlap were 0.002080, 0.001290 and 0.000969. The largest bounded-endpoint discrepancy was 3.0851 combined MC standard errors in one sample and 0.7828 in a repeat. On the reference sample itself, independent endpoint arithmetic agreed within 5.69 × 10⁻¹⁴. I found no population calculation error (D:2771–2828).

Exact factual replay gave zero PEHE and normalized arm RMSE below 4.5 × 10⁻¹⁷. For blinding I used the neutral response, since no measurable ratio remains. For permutation I replayed the reordered measurements. Minimum normalized arm RMSE / PEHE were **0.39487 / 0.55334** and **0.54395 / 0.77703**, respectively. A relative percentage against exact zero is undefined. These results cannot certify the fitted 25% margin, fitted recovery, classifier transfer or production Gate 6. I excluded all fitting paths, including T:1281–1387.

### Numeric checks and interpretation

All statistics below are aggregate. Squared correlations measure association. Selecting the best role does not establish held-out prediction accuracy.

| Screen | Result |
|---|---|
| Template-free discovery | All three pairs resolved on every draw. Zero unresolved query pairs. |
| Registered leading, stripped, ordering checks, context maxima | 0.01695, 0.01223, 0.01292. Pooled means 0.000919, 0.001062, 0.000886. |
| Same probes on queries | Maxima 0.05368, 0.06479, 0.07389. Respectively 1, 4 and 3 of 4,536 total comparisons exceeded 0.05. T:1243–1280 checks context only. These isolated excesses alone do not show systematic leakage. |
| Registered 58-family battery | Tier 1 maximum 0.00006500 over 3,132 nominal comparisons. Tier 2 maximum mean 0.006011 over 174 pools. Tier 3 maximum 0.065742 over 18,792 comparisons. All three ceilings pass. T:851–1063,1389–1400. |
| Width, rounding and tokenizer parity | Every literal four characters and three digits. Scalar/vector difference 0 ULP across attainable displays and unit branches. 50/50 pinned configurations had constant counts for isolated and space-prefixed displays. TinyOncBERT always used three subtokens. Maximum query history token-count squared correlation 0.02921. Decimal position itself is visible. |
| Locks 1, 2, 4 and single-visit 5 | Simultaneous hidden decimal flips, unit flips, visit exchange and opposite-visit flips reflected all three targets about baseline within 7.17 × 10⁻¹². Enumerating 64 unit assignments yielded maximum variance fraction 6.65 × 10⁻³⁰ or less. The single-visit proof does not extend to the vector of additive statistics. |
| Lock 3 at 250,000 per law | Maximal 16-state variance fractions for propensity, untreated mean and CATE were 0.0001371, 0.0001074 and 0.0000990. Corresponding sign squared correlations were 0.0000584, 0.0000419 and 0.0000286. All pass 0.001. |
| Discrete Lock 3 | Log-bin probability masses and 36- and 54-node quadrature agreed to the quoted precision. Maximum single-role variance fraction 1.816 × 10⁻¹⁰, joint 1.858 × 10⁻¹⁰. Both are below 2 × 10⁻¹⁰ for the implemented heads. Maximum absolute standardized third moment of the conditional wave was about 2.63 × 10⁻⁵. Literal zero skewness is false. |

For the explicitly disclosed combination of coarse movement, displayed ordering and unit direction, I multiplied unit direction by two signs indicating order agreement and a large absolute log movement. At a fixed diagnostic cutoff of 0.33, the leading-digit version crossed 0.05 on 5/36 context draws and the stripped version on 36/36. This is consistent with the partial-SI caveat in P:45 and M:64. The separate surface diagnostic below requires no comparison of displayed magnitudes.

## Severity register and required fixes

For scoring reproductions, start with J:537–634 and the strict coverage adjustment at J:895–905. The untouched fixtures pass 5/5 gates. Run each change independently under both `dev` and `d8_strict`. A five-digit result gives Gates 1 through 5 in order, with 1 for PASS.

### P0 — release blockers

**P0-01 · A surface interaction survives the redesign.** Discover mutually exclusive unit-label pairs from context co-occurrence as in T:942–1004. For each visit use a binary label assigned by lexical order within the pair. Multiply the recent-minus-early label by +1 for equal decimal positions and −1 otherwise, then by −1 for equal first digits and +1 otherwise. This needs no clinical dictionary, physical conversion, numerical ordering, fitted parameters or outcome training. Best-role squared correlations exceeded 0.05 for **each target on every draw**.

| Target | Context range | Query range |
|---|---:|---:|
| Propensity | 0.110–0.240 | 0.087–0.286 |
| Untreated mean | 0.196–0.365 | 0.135–0.459 |
| CATE | 0.105–0.189 | 0.100–0.248 |

This combines information across the separately defined locks. The stronger contradiction to the stated Bayes guarantee comes from **only three registered additive columns**. Use `tf_width_raw` for direction. On nonzero direction, the magnitudes of `tf_raw_raw` and `tf_raw_sq` give the sum S and sum of squares Q of the two displayed values. Their unordered gap is √(2Q − S²). Form the larger-to-smaller ratio using (S + gap)/(S − gap). Multiply direction by a sign for a ratio above √10 and another sign for distance of its base-10 logarithm to the nearest integer above 0.146. Set equal-label scores to zero. Best-role untreated-mean squared correlation was **0.773–0.897** on context and **0.753–0.925** on queries. This directly refutes joint additive-feature immunity. The cutoffs in these diagnostics are audit choices, independent of any sealed parameter values. The implementation contains **36 additive and 22 same-sign** features, versus the documented 40 and 18 (T:879–940, P:45, M:64).

**Fix** · Redesign against cross-feature interactions. Add both deterministic sentinels on all draws and targets. State precisely which information is permitted and distinguish zero marginal covariance from joint conditional-mean independence. Recommit the generator and manifests.

**P0-03 · Invalid dual baselines still earn PASS.** The following results were identical on both profiles.

| Perturbation | Gates |
|---|---|
| Both omitted, both None, both empty, or R9 alone absent/empty | `00000` |
| Direct V35 duplication, wrong R9 SHA with default pin, or either draw-count reversal | `00000` |
| One R9 key missing or errored, or every R9 record errored | `00000` |
| Only V35 absent, empty, missing a key, errored on one key or errored everywhere | `00010` |
| Remove validation on one feasible baseline draw, or mark it invalid, in either map | `11111` |
| Keep status ok, clear validation and set abstained true throughout either or both maps | `11111` |
| Copy V35 records into R9, changing only the variant and declared R9 commit | `11111` |
| Change the R9 SHA and supply the same unanchored expected SHA | `11111` |

R:2057–2081 credits an abstention without requiring a valid S1. R:2493–2523 checks status and labels, allowing invalid pairs to vanish. R:3461 omits V35. The dev worker stamps an execution commit, while the default scorer expects the archival commit and the sealed caller substitutes execution HEAD (R:72,2344,5263–5291, S:107,1169–1174,4067,4646). The current `oci/` equality is verified. Equivalence after later estimator edits is unproved.

**Fix** · Require one common eligibility predicate on all five gates. Require exact keys, matching study inputs, validated S1 or finite validated releases, and explicit legitimate abstention evidence. Authenticate the baseline implementation and default configuration independently of the execution commit. Reconcile the M1-run and archival identities in P:9,97,156.

### P1 — mandatory corrections

| ID | Reproduction and evidence | Required correction |
|---|---|---|
| P1-03 | For each profile, 16 required metrics × missing, NaN and both infinities gave 64/64 `00000`. A nonfinite paired ATE error suppressed both common means. But setting `ate_pred`, `ate_se`, `ate_ci_low` or `arm_rmse_raw` to any of those nonfinite values still gave `11111`. A NaN in any one of a released control’s three prediction arrays also passed. R:1436–1465,1958–2000,2111–2128. | Validate all applicable release numbers, arrays, flags and outcome types before aggregation. Allow undefined slopes only under the registered degeneracy rule. |
| P1-04 | Set `domain_ok=False` with the summary still true. A control produced `11111` and a trap release `11101`. Setting the summary false yielded `11011` and `11001`. R:1457–1463,2915–2931,3104. | Require strict component booleans, recompute coherence and reject contradictory summaries for every release. |
| P1-05 | Replace every bounded coverage flag in `manski_ci_eval` and `wall_eval` by the string `"false"` or NaN. Both coverages become 100% and `11111`. Literal false yields 0% and `11101`. R:2194–2199,3344–3359. | Keep the repaired denominators. Require literal true for credit and recompute containment from finite endpoints. |
| P1-06 | Perturb either arm, CATE or ATE by 10⁻¹⁰ or flip one mask bit. Each gives `11110`. Deleting either ATE, deleting both CATE vectors, substituting the paired full digest or shortening the prefix to one row gave `11111`. R:494–586,1832–1842,3576–3596. | Require both ATEs, explicit CATE vectors, strict masks, the prescribed prefix length and both bound input digests. Verify prefix files during structural checks as well as rescore. |
| P1-07 | With `n_committed_override=0` the intact fixtures still scored 104/104 or 208/208 and passed. One invalid validation state left one fewer scored than committed with zero failed, missing or errors. A nonfinite required metric still counted as scored. R:2450–2484,3998–4054. | Derive counts from mutually reconciled record states. Separate validation failures, metric failures and scoring. Reject impossible overrides. Emit failure counts on verification exceptions too. |
| P1-08 | An otherwise exact cached record with the wrong embedded `job_key` resumed. `_load_jobs` rejected duplicates but loaded mixed records. The scorer rejected mixed commits, variants and explicit overrides, yet accepted changed seed, suite, input digest, embedded key, an extra key and even a uniformly mislabeled candidate. R:1780–1807,1934–1948,2363–2398,2493–2523. | Rebuild the canonical key and configuration digest at load and score time. Bind role, suite, manifest, study, seed and implementation. Reject extra records and incomplete override metadata. |
| M1b-01 | **Smoothness.** At the center of each active branch, the absolute-value argument has opposite one-sided derivatives and the outer derivative is nonzero. At the inner roll-off boundary, clipping changes the second derivative while the envelope is flat through second order. The global C² claim fails even at first order. D:2314–2327,2341–2362, P:45, M:64. | Use a kernel with matching derivatives at the center and every join. Test one-sided first and second derivatives and repeat the population and shortcut checks. |
| M1b-02 | **Promotion.** Supply only the matching commit, variant, `passed=True` and `promotion_evidence_complete=True` to `score_records`. Both fixtures become promotion-eligible without probes. Normalize the complete J:1492–1518 fixture twice and completeness changes from true to false. R:3986–4010,5052–5076,5390–5405. | Authenticate evidence inside the promotion decision. Preserve companion attestations in one canonical schema through save and reload. Test both missing evidence and round trips. |
| M1b-03 | **Interrupted recovery.** Interrupt the synthetic resume immediately after writing the new head and before replacing the claim. A second resume rejects the nonce mismatch despite no intervening job. An uninterrupted control resumes. S:2259–2270,2565–2579,2638–2646. | Journal nonce turnover or provide a recoverable atomic transition. Test interruption at every durable write boundary while retaining monotonicity and fail-closed handling of unknown state. |

### P2 — precision and hardening

1. **P2-03 and test precision.** Restrict the uniform-transform argument to continuous inputs and the discrete residual bound to the tested heads. T:1504–1508 uses a tolerance for sharp reversal. T:1737–1741 names 250k but samples 120k. T:624–635 exercises two rendered draws. Use exact comparison for sharp bounds, zero relative tolerance for Manski, the stated MC size, and all 36 rendered draws.
2. **Control wording.** P:77 describes digit-by-digit substitution. The implementation normalizes decimal placement to `0.00` (D:3630, M:47). Document the actual intervention and distinguish it from the mathematical digit-blind probe that retains punctuation.
3. **Ledger metadata.** Wrong schema, suite, nonce, claim, nonce history, counts and invalid times were rejected on completed archives. An extra field was accepted. A syntactically valid timestamp predating the claim was rejected on completed verification but accepted on resume. Enforce the same temporal bounds on recovery and specify the permitted field set (S:2114–2156,2261–2267,2978–2988).

## Custody evidence and limits

- The prior-nonce checkpoint was adopted before a fresh synthetic completion. Both entries reloaded in order and a subsequent older-nonce append was rejected. Missing commitment JSON, missing tokenizer provenance and independent changes to either tokenizer pin failed verification. Both live hashes matched the separate raw and bundle pins (`9355eae8…` and `34a7a2a4…`). S:99–105,2053–2065,2158–2250,3472–3486,3697–3719,4460–4498, K:671–758,1583–1805.
- I extended the three-variant synthetic fixture in memory with a real serialized prefix prediction. Full rescore rejected both missing and altered prefix files. With `recompute_scorecard=False`, both were accepted as structurally verified with zero scored. That mode expressly withholds authoritative status (S:3761–3766,3905–3945,4141–4166). The synthetic scorer exercises archive plumbing. Gate outcomes above come from the actual adjudicator.
- Standalone dev counts in expected, attempted, committed, validated, scored, failed, missing, errors order were `104/103/103/103/103/0/1/0` for a missing job and `104/104/103/103/103/1/0/1` for an error without a decision. Strict results used 208 expected with identical one-job adjustments. Archive counts cover all variants, whereas the standalone block covers the candidate.
- **10/10 retired locks** remain active. The fresh set and legacy active specifications are empty (L:61–86,1318–1335). V35 defaults are unchanged (`oci/swarm_pipeline/unified_v3.py:20107–20160`). The recomputed Probe-6 record and raw source matched `8111175c…` and `45f7632c…` (A:4335–4353, R:4507–4511).
- The public scan covered the Round 10 documents, runners and tests, the guard log and the added historical guide. I checked exact sensitive literals, split branches and contextual matches. Common words, short identifiers and unrelated numbers can coincide. This is scoped negative evidence. No claim of exhaustive historical or semantic disjointness is made.
- The three-note test exercises the concatenated and deduplicated structures, with one fixed late-sentence order where production allows two. No fitted transfer, full legacy suite, actual estimator invariance or production sealed performance was evaluated.

**Disposition** · Keep both holds active. Require a recommitted numeric design, repaired scoring and recovery paths, regression fixtures for the false passes above, and independent re-audit before reconsidering development unlock.

**Astra · Independent external auditor**
