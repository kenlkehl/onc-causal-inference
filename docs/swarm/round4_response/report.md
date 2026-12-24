# Round 4 response to Gemini’s independent audit

24 December 2026 · `onc-causal-inference-swarm-lab` · Review of `10552928` · Synthetic data only

**Keep V3.5 in development.** Leave kernel centering, signed kernel interactions and MIL off by default. The previous comparison cannot settle whether the proposed interactions help. We fixed reproducible calculation and decision errors. Confounded nulls, missed loss of support and degradation with irrelevant features still limit use of the estimates.

The source review was `independent_unified_pipeline_10552928_round4_audit_2026-12-24.md`. This response uses its finding numbers. The [original decision](../round4/report.md) remains a record of the frozen version. We read the original predictions and regenerated truth for diagnostics. **We never refit a method on R6.** All new fits used public fixtures, simulated features or historical development splits. The development comparisons were chosen after seeing prior results. They cannot establish out-of-sample improvements.

## Repairs and limits

| Finding | Decision and evidence |
|---|---|
| R4A-1 · Early mortality | Fixed the marginal restricted mean survival time (RMST) check. At a horizon of 100, one withdrawal followed by 49 deaths now gives the KM interval [55, 55] and a supported horizon of 100. With one withdrawal, 15 deaths and four complete survivors, the horizon also stays at 100. Heavy withdrawals still trigger the count guard, an unresolved tail still triggers failure and very low censoring survival has a separate safeguard. |
| R4A-2 · Prespecified groups | Count all cells and sum the mass of their disjoint empty-arm cells once. Ten empty groups among 40 groups of nine now withhold the estimate under the default policy and flag the corresponding queries. Five empty groups among 60 groups of three are also caught. Incompatible numeric and text labels fail before fitting. Byte labels normalize to strings on a private copy. |
| R4A-3 · Numerical ties | Both KM calculations group normalized times within `1e-12` of the first time in a group and process deaths before censoring. The anchor prevents a chain of close visits from merging distinct groups. The tests cover both directions of a one-unit floating-point perturbation, multiple horizons, zero and genuinely distinct times. |
| R4A-4 · Query warnings | Removed the early exit after a study-level trigger. Both views at depths 2, 3 and 4 now complete. Smaller out-of-fold groups can warn patients with corroborating evidence. An additional two-column screen covers tables up to 64 cells without enlarging the population abstention rule. This improves the search, with sensitivity and specificity on fresh laws still unknown. |
| R4A-5 · Poisson tail | Clamped negative expected counts from roundoff to zero while preserving small positive means and a tail probability of one when the observed count is zero. |
| R4A-6 · Kernel scope and stability | Split the options. Rank selection drops an incomplete repeated eigenspace. Clipping limits a tied block by its Euclidean norm, preserving rotations. Masked training rows are zero in both modes. Tests exercise ties with signed terms active, boundary ranks, large features and query isolation. Landmark selection can still depend on order when approximate Nyström features have tied ranking keys. |

The [survival](../../../tests/test_audit_r4_rmst.py), [overlap](../../../tests/test_audit_r4_support.py) and [kernel](../../../tests/test_round4_tensor.py) regressions include both the reported examples and controls.

**How to interpret support.** A zero empirical KM survival tail resolves the plug-in tail integral under the censoring assumptions. It gives no assumption-free proof of point identification for the population. To separate withdrawals from deaths, the marginal count diagnostic compares survivors at the horizon with the existing five-person floor and with the KM estimate of the count without censoring, `n_H / G(H−)`. It treats a drop below the floor as censoring-related only when the latter estimate reaches the floor, capped at the original arm size. This is a finite-sample heuristic.

Prespecified groups with an empty arm invoke the default study gate at a combined context mass of at least 2%. A caller can select `warn_only` for empirical empties. An explicitly declared exclusion with an empty arm still triggers withholding even below 2%. Query labels affect patient warnings only. Empty cells can arise by chance, especially when callers specify many tiny strata.

The frozen route-restriction draws missed 66 of 66 unsupported queries lacking controls and 33 of 85 lacking treated observations. Five-level columns bypassed the old joint table. The tree screen recorded groups of 20 and 21 on one side but required 24 to propagate a rule, and stopped once the other side triggered abstention. This explains a failure path. The frozen outputs cannot reveal every deeper rule that would have fired. We make no revised sensitivity claim for R6. The three false alarms in the follow-up example also remain in its record.

The supplemental screen uses fully observed columns, skips the pass above 32 eligible columns, and requires at least 12 observations in a pure cell. It tests separation from the marginal allocation by a two-direction hypergeometric tail adjusted for the Cartesian search size. The existing tree screen still requires at least 24 observations and 4% mass for a hard trigger. A smaller tree warning requires at least 12 observations, propensity corroboration and both separation checks. These are warning heuristics. Neither weak overlap nor a zero population probability follows from a finite pure cell. An unflagged patient has no guarantee of overlap.

A [separate simulation](pair_screen.csv) isolates this two-column warning on a 6 by 7 grid with 250 draws per condition. At ten patients per cell the minimum count excluded every cell, including both truly deterministic cells. At 24 per cell it flagged 500 of 500 deterministic target cells across the draws. When the minority treatment probability was 5% it also warned on 129 of 500 target cells (25.8%). At 64 per cell that rate fell to 4%. No background cell with equal allocation triggered. This illustrates why the pair screen only warns. It does not evaluate the sensitivity of the complete pipeline.

**Model scope.** `use_centered_tensor` controls the structured kernel factor in eligible assignment and pooled outcome candidates. `use_mkl_signed_interactions` adds treatment-by-axis terms to the pooled binary or continuous outcome model. Its default of `None` inherits the centering flag for existing callers. Explicit booleans give all four combinations. We did not copy these terms into survival hazards, Riesz balancing or final effect learners. Those components solve different problems and would each need separate validation. Fitted propensities and outcomes can still change downstream support decisions, weights and effect estimates.

## What the experiment can establish

### R4A-7 and R4A-8 · Why the benchmark cannot decide the mechanism

Only two of eight laws use text. For those two laws we enumerated the finite grids, removed row and column means, and added the grand mean. The largest absolute residual across `logit((e − .10)/.80)` and both arm-specific linear predictors was below `3e-14`. The binary outcome uses logits here. A nonlinear inverse link can induce risk-scale interactions. The within-text recurrence variable uses two note features. The proposed mechanism needs a product between structured and text features.

The four identifiable text-free laws contributed four zero changes by construction. The two note-bearing laws averaged **+0.002124** in scaled absolute population ATE error, versus **+0.000708** over six identifiable laws. The latter remains the prespecified broad comparison. The former is a post hoc description of four exposed draws. The R6 result provides little information about a product mechanism. The two short templates, no partial notes, and inactive numeric branch further restrict its scope. Strong lexical separability and small pooled weights are plausible explanations for little impact. They do not identify why the downstream error moved.

We ran an independent [component experiment](../../../scripts/swarm/round4_factorial.py) using one informative and three distractor sentence vectors, 320 training and 200 independent evaluation patients per draw. Each cell uses the same data within a draw. The product regimes use the first structured covariate times the signed text feature in treatment assignment and outcome prognosis. Effect amplitudes are 2, 0 and 0.15. The additive control uses the text feature alone in place of the product. These are means over **five** draws per regime from [80 rows](components.csv). Each entry gives **propensity RMSE / treatment-effect RMSE (PEHE)**. Smaller is better.

| Regime | Neither option | Signed only | Centering only | Both |
|---|---:|---:|---:|---:|
| Product effect | 0.1795 / 1.9867 | 0.1795 / 1.9669 | 0.1349 / 1.9731 | 0.1349 / 1.3315 |
| Additive effect | 0.0932 / 2.0000 | 0.0932 / 0.2627 | 0.0902 / 2.0000 | 0.0902 / 0.2505 |
| Product confounding, null | 0.1795 / 0.2804 | 0.1795 / 0.2804 | 0.1349 / 0.1674 | 0.1349 / 0.1674 |
| Product confounding, weak effect | 0.1795 / 0.3394 | 0.1795 / 0.3394 | 0.1349 / 0.2297 | 0.1349 / 0.2297 |

For a strong product effect, centering reduced propensity RMSE by about 25% and the two options together reduced pooled PEHE by about 33%. For the additive control, signed interactions alone explain most of the gain. The small additional change from centering went in the opposite direction from Gemini's single example. A general additive penalty is unproven. These tests use the actual kernel candidates with synthetic, pre-embedded sentences. They bypass the encoder, ensemble weighting and final heterogeneity decision. A second run reproduced the CSV byte for byte.

### R4A-9 · Matched historical comparison and interpretation

For a fair comparison of the **original** estimators we paired the [published baseline](../round4/corrected/) with [nine new development runs](archived_centered/) from the same locked source, `82949bab`. Input hashes, draw zero, estimator seed zero and CPU settings match. These are distinct from the earlier preliminary pilot. The [paired records](matched.csv) give a mean scaled absolute ATE error of 0.092146 versus 0.092067, and mean scaled PEHE of 0.189940 versus 0.190142 over the seven identifiable studies. Both covered the population ATE on five of seven. Both missed zero on R4 01 and R5 02. Both released point estimates on R5 03 and R5 05, missing all 86 and 42 unsupported queries respectively. Those two stress studies are excluded from the error means. One exposed draw per study provides little precision.

**A single residual product can have the wrong sign.** On the historical R5 01 null the baseline raw out-of-fold augmented inverse-probability weighted (AIPW) estimate was −0.21017. It equals the oracle score (−0.03012), plus the nuisance residual product (+0.15013), realized assignment term (−0.21182) and outcome-weight term (−0.11835), up to rounding. The reported targeted estimate was −0.17112. The [recheck](recheck.py) verifies the raw identity per observation wherever the required outcome and overlap conditions hold. For treatment indicator I, arm probability p, outcome mean μ, estimate m and inverse weight α, the three corrections to the oracle arm score are

- `(1 − pα)(m − μ)`
- `(p − I)α(m − μ)`
- `I(α − 1/p)(Y − μ)`

The contrast subtracts arm zero from arm one. Only the first correction describes conditional drift under suitable sample splitting. The calculation does not reconstruct the final targeting step.

### Current full estimator on public development draws

We selected two contrasting development studies after the original trial. We used the same frozen TinyOncBERT, no MIL, and the repaired estimator for all eight fits. Each value is on the original outcome scale. The [full results](factorial.csv) include matched hashes, intervals, assignment diagnostics and the decomposition above.

| Study and quantity | Neither option | Signed only | Centering only | Both |
|---|---:|---:|---:|---:|
| R5 02 · ATE, truth 0 | 0.246959 | 0.246959 | 0.246358 | 0.246358 |
| R5 02 · PEHE | 0.245987 | 0.245661 | 0.244629 | 0.243913 |
| R5 02 · SD of estimated effects | 0.054834 | 0.054667 | 0.069833 | 0.070036 |
| R5 08 · ATE, truth 0.425627 | 0.490340 | 0.490340 | 0.490311 | 0.490311 |
| R5 08 · PEHE | 0.691337 | 0.691337 | 0.691647 | 0.691647 |

On the multimodal null all four intervals exclude zero. Centering slightly reduced PEHE but increased spurious spread across patients. On the powered study with partially missing notes the bundled option slightly increased PEHE. At fixed centering, toggling signed terms left the stored out-of-fold nuisance predictions and weights exactly unchanged on both studies. The largest individual effect changes were 0.00494 and 0.01157 on R5 02 and zero on R5 08. These are end-to-end results on two known draws. The component example alone would overstate the case for promotion.

**Unresolved support failure.** The [repaired default](support.csv) still released an estimate on R5 03 (+4.194 days) and R5 05 (+0.0212 risk difference). It missed 86 of 86 queries in the first follow-up gap and 42 of 42 in the second treatment gap. R5 03 combines note-derived traits and laboratory measurements. R5 05 combines a continuous threshold and a note-derived trait under highly imbalanced assignment. These groups were never supplied to the estimator. The corrected prespecified partition and simple discrete screens cannot reliably reconstruct them. Both intervals happened to cover the simulated truth. Coverage of one compatible truth cannot justify point identification. We did not insert generator-specific features or thresholds into the estimator.

## Verification and retirement

**R4A-10.** **553 tests passed, one skipped.** The [verification record](verify.md) covers all 20 canonical files plus four new regression files. The CUDA memory check requires a GPU and the run used CPU. All five original public checks passed with one fold worker, including the confounded-null reversal check (gap 0.00345). The additional note-order check had zero error for both configurations. Boilerplate shifts were 0.00291 and 0.00319 against 0.05. Small-sample binary and continuous checks passed. Normalized RMST swap and horizon errors were below `2e-14`. We ran tabular-only checks once on the default and ran the text check in both modes. These controls use different synthetic laws from the harder development studies.

**The [noise check](noise.csv) failed all five times.** Each draw added 200 independent noise columns to eight signal columns, keeping patients and outcomes paired within the draw. Data seeds 61 through 65 and estimator seeds 0 through 4 varied together. PEHE ratios were 1.443, 1.664, 1.394, 1.561 and 1.576. All exceeded 1.25. For seed zero, error rose from 0.25800 to 0.37217. All five ATE comparisons stayed within the existing limits. The probe compares the query ATE, distinct from the population ATE used for the historical trial. The common failure is individual-effect accuracy. This tabular check gives no direct evidence about text encoding. We kept the original thresholds and did not tune to the exposed draws.

The [release-check command](../../../scripts/swarm/post_round4_probes.py) requires all 14 records and exits nonzero for any failed check, including diagnostics marked optional by the legacy benchmark. This is a local evaluation rule. No changes were made to the historical scoring protocol. The [gate tests](../../../tests/test_round4_probe_gate.py) confirm that the known failed results reach the caller and detect missing, relabeled and inconsistent noise records. A passing unit suite alone is insufficient to clear this check.

**R4A-11.** R6 had already been consumed when the forged-revision weakness was found. The [current driver](../../../scripts/swarm/round4_trial.py) rejects preparation, launch and new scoring, including direct Python calls. The old implementation remains reproducible from Git. The [read-only verification procedure](../round4/integrity.md) covers the publication, derived files, probes, source export and entire saved development payloads. The original development records lacked a whole-file hash. Adding a fake field now breaks verification and new runs record a digest over every byte. The summarizer cross-checks intervals, coverage, propensity R² and applicable residual products. The development runner passes the RMST horizon to prediction validation.

These checks bind historical files to a trusted revision after publication. They cannot retroactively prove isolation, timestamps or exclusive access under a shared account. For a future trial, derive the revision from Git, require the intended sources to match it and run from a clean export with an independently recorded inventory. Bind the plan, full environment specification, tests, generator, scoring and reporting scripts, then freeze predictions before opening truth. Keep analyst tooling separate from the factual worker. Record any later amendments.

**R4A-12.** Added R6 to the [retirement registry](../../../scripts/swarm/run_sealed_eval.py) and [honesty log](../honesty_guard_log.md). The merger checks the suite on shards and records even if they claim active status. Both R6 lexicon identifiers are covered by [static checks](../../../benchmarks/swarm_bench_v1/anti_cheating.py). Added [treatment-reversal and within-context surface tests](../../../tests/test_adversarial_healthcare_r6_dgps.py). Recorded trial duration was 496.1 seconds from first start to last stop versus 5,405.3 seconds summed across the 32 jobs with 12 concurrent slots.

## What would change the decision

A future trial needs fresh laws. We did not create or open R7. Lock the primary contrast and loss over the exposed population before any outcomes are reviewed. Keep no-text invariance and safety outcomes separate. Give nulls, unidentifiable cases, ATE and heterogeneity their own decision rules. For a candidate aimed at modifying effects, include a powered effect-recovery endpoint and compare to the model's own flat prediction.

- Use a majority of note-bearing laws, for example six of eight. Include actual structured-by-text products separately in assignment, prognosis and treatment effects, an additive control, and a confounded null. Check interactions on the intended link scales and measure how often the candidate contributes.
- Vary note availability, filler and timing, include numeric mentions and verify the numeric pathway activates. Specify whether missingness leaves identification possible from observed information. Include weak and strong heterogeneity, moderate multimodal support failures and matched supported controls.
- Start planning around 800–1,600 context patients and at least five independent draws per law. Use pilot variability to size the final paired comparison and quantify uncertainty across laws. Two draws at 360–480 patients give little precision. Requiring a large marginal naive-bias-to-SE ratio everywhere would discard useful cancellation and weak-confounding controls. A small marginal bias can coexist with strongly nonrandom treatment.
- Before promotion, require credible performance on independent high-dimensional studies, difficult confounded nulls and both patient- and study-level support tests. Measure false alarms as well as misses. The current evidence does not clear those criteria.

See [reproduction instructions](verify.md) and [stored diagnostics](diagnostics.json).
