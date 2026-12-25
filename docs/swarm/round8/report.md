# Round 8 decision on UnifiedCausalPipelineV35

25 December 2026 UTC · `swarm/bounds-and-hillclimb` · Synthetic studies only

**Keep the repaired V3.5 default with encounters off. Keep the new sequence mode available for explicit use.** Access to dated encounters substantially reduced both average and conditional effect errors where both methods returned estimates. Sequence mode also missed every structural treatment gap, withdrew four estimates in supported studies, and failed the common noise test. Off itself missed the treatment gaps and nearly all the follow-up gaps. Neither setting can establish that the full population effect is identifiable.

[Explore the six comparisons offline](compare.html) · [Use encounter histories](use.md) · [Diagnostic tables](diagnostics.md) · [Verification and commits](reproduce.md)

## What changed

The swarm schema originally had notes, labs, vital signs and patient-reported outcomes. Encounter codes were already handled by a separate longitudinal model. I found no evidence they had been removed from the unified estimator. Round 8 adds a [dated visit stream](../../../oci/swarm_pipeline/schema.py), [Parquet import](adapter.md) and [fold-specific features](representation.md) for settings, ICD-10-CM and CPT. An unavailable feed, an observed feed with zero visits, unavailable code systems and observed empty lists remain distinct.

`encounter_mode="presence"` adds observation patterns, utilization and service timing. `"bag"` adds unordered content. `"sequence"` also adds term position, recency and adjacent-date overlap. These are bounded summaries, so distinct sequences can become indistinguishable. Service and availability must both be known by the treatment decision. The [usage example](use.md) shows how to supply all five history streams and how to check actual feature use. An experimental manual screen, `use_wide_screen=True`, was evaluated separately.

## Did encounter access help?

The [protocol](protocol.md) fixed **sequence versus off** as primary. All four encounter modes faced the same full-record targets on 96 studies from 12 synthetic laws. The [independent recount](independent.json) agreed with the official calculation across 400 scheduled outputs and 496 paired comparisons. Of the 400 jobs, 26 withheld before fitting. There were no worker failures or retries.

| Primary loss | Paired | Off | Sequence | Change | Monte Carlo SE | Better / worse |
|---|---:|---:|---:|---:|---:|---:|
| Absolute population average treatment effect (ATE) error | 60/64 | .10784 | .05641 | −.05143 | .00518 | 41 / 19 |
| Conditional effect error (PEHE), powered laws | 32/32 | .68846 | .49565 | −.19281 | .00709 | 30 / 2 |

PEHE is the root mean square error of the predicted conditional treatment effect across query patients. Both losses are divided by the law’s outcome SD under fair randomization, averaged within law and then equally across laws. The reductions were **47.7% and 28.0%**. These are conditional on both methods making an eligible estimate. The SEs describe repeated draws of these particular laws. Eight draws per law give limited evidence about coverage or new settings.

The ATE comparison improved in four of eight laws and worsened in four. Its four missing pairs were all in `home_register`, including draws where off had larger errors. Off’s scaled absolute error averaged .0732 on the four withdrawn draws and .0332 on the four retained ones. Sequence averaged .0518 on those four retained draws. The incomplete comparison vetoes promotion under the protocol. Dropping any single law left both overall changes favorable. Giving the seven ATE families equal weight in a post hoc check reduced the improvement from .0514 to .0434.

### Which information mattered?

| Change in available information | Paired ATE studies | Change in scaled ATE error | Change in scaled powered PEHE |
|---|---:|---:|---:|
| Presence versus off | 64 | −.01563 | −.09849 |
| Bag versus presence | 60 | −.00517 | −.04375 |
| Sequence versus bag | 60 | −.03004 | −.05058 |
| Bag versus off | 60 | −.02139 | −.14223 |

All PEHE comparisons used 32 pairs. The ATE rows use different subsets. The [common-release tables](diagnostics.md#where-the-differences-come-from) put all four modes on the same patients.

- **Observation and utilization.** In `clinic_link` the billing network reversed its capture pattern. Mean ATE changed from +.279 with off to −.344 with sequence, against truth −.439. Presence alone gave the best PEHE there, 1.74 compared with 3.97 for off and 1.98 for sequence. All four representations omit delivery delay as a predictor. Even an oracle knowing visit count, age and pressure but missing delay has a [population RMSE floor of 1.02](information.md).
- **Code content.** In `sugar_chart`, PEHE was .283 with presence, .180 with bag and .181 with sequence. Without this law, bag slightly worsened powered PEHE relative to presence, by .01005 scaled units.
- **Order.** In `knee_course`, sequence cut PEHE from 5.21 with bag to 3.67. Without this law, sequence slightly worsened powered PEHE relative to bag, by .0039 scaled units. The two related knee laws accounted for 90% of the net ATE improvement of sequence over bag. Among the remaining six laws that advantage was .0039.
- **Within-visit linkage.** In `balance_training`, where diagnosis–procedure pairing matters, sequence never beat its own constant ATE prediction in eight draws. Seven predictions were flat. Mean PEHE was 107 days. [Two possible histories](information.md#exact-loss-of-within-visit-pairing) with opposite conditional effects of +118 and −119 days have identical features even with every term retained.

Overall, sequence beat its own constant prediction in 24/32 powered studies, up from 17/32. In a [post hoc decomposition of squared error](diagnostics.md#error-around-the-query-mean), 96.7% of the powered reduction came from recovering patient-to-patient variation. In the weak knee study, 97.9% of the reduction instead came from correcting the mean. The pooled [missing, empty and populated feed results](diagnostics.md#query-patients-by-observation-state) are descriptive. Missingness is informative in some laws, and the patients in these groups differ.

## Why the default stays unchanged

**All four encounter modes missed the treatment gap.** In `winter_policy`, 379 query patients had zero probability of treatment. Sequence mode assigned these patients a mean predicted treatment probability of .173 and flagged none. It returned point estimates in all eight studies with no identification bounds. Two estimates fell outside the entire compatible population range of −.20283 to −.01723. Off placed all eight outside. The [support inspection](support.md) shows how moving one exacerbation from day −100 to −80 can change propensity from .49 to zero without changing a single raw feature. This illustrates a limitation of the representation. The default screen also has finite search and sample limits. The optional joint screen was off.

**Follow-up improved at a price.** In `home_transfer`, sequence withheld 8/8 estimates compared with 1/8 for off and correctly localized 577/650 affected patients compared with 4/650. All eight sequence bounds contained the compatible interval, but their mean width was 460 days for a compatible width of 61 days under the stipulated assessment schedule. Across all studies, warnings on supported query patients rose from 17 to 329 out of 23,547. Of 312 new false warnings, 293 came from `home_register`, where late follow-up is very sparse but positive. Bag and sequence both withheld four of eight there. Each withdrawal preceded the fitted treatment support assessment.

**Intervals still miss important nulls.** On the 76 common identifiable releases, nominal 95% intervals covered 48 with off and 68 with sequence. The four other off intervals all covered the truth before withdrawal. On the 60 common multimodal releases, hits went from 32 to 52, with little change in average scaled width. On the 20 shared multimodal nulls, coverage went from 11 to 16. All five gains came from `winter_window`. In `daily_function` each method missed three of eight. Both opened the heterogeneity gate once across the nulls, on different draws. Sequence introduced a new opening despite the unchanged total.

**Noise remains unresolved.** All four encounter modes failed all five [public noise checks](public_tables.md#added-noise) without encounters present. With 200 irrelevant columns added, the median noisy-to-clean PEHE ratio across the five paired draws was 1.601, above the 1.25 ceiling. All ATE guards and the other eight public checks passed. The separate wide screen preserved clean PEHE and reduced mean noisy PEHE from .4962 to .4638 but passed only one of five noise checks. On 16 new tabular controls, wide reduced scaled PEHE from .1575 to .1396 and increased scaled absolute ATE error from .0371 to .0396. Across those controls the four encounter modes were identical.

The [seven failed criteria](results/summary.json) were incomplete ATE comparison, a new null opening, new supported withdrawals, new false warnings, incomplete structural withholding, incomplete compatible range containment and public robustness. A missed structural gap shared by both modes can pass a relative check while failing an absolute requirement.

## What the audits changed

The [technical response](../round7_response/report.md) records repairs to text transfer, sparse regression and support checks. The [conceptual response](gemini_review.md) addresses all eight concerns at the revision Gemini reviewed. We separated the encounter comparisons from manual screening, rechecked public results on the closing source, and examined the actual targeting weights. A [constructed null](balance.md) supports Gemini’s concern about interactions missing from direct calibration. On common multimodal null releases, the [measured imbalance](diagnostics.md#what-the-targeting-weights-balance) in recent codes fell from .075 to .039 with sequence, while recent codes × words rose from .038 to .043 and mean effective arm size fell from 437 to 396. Better marginal balance alone does not settle residual confounding.

The [independent design review](review_identification.md) also found new shortcuts. Word lengths distinguish all 25 first-sentence templates. Completeness and range isolate the four active tabular columns in all 16 control contexts. The frozen text encoder ran, but the notes had no numeric mentions. These tests cannot validate semantic extrapolation, numerical text extraction or real-world performance. They establish that the new stream can materially help in specified settings, with clear limits on transfer, support and clinical interpretation.

The Round 8 panel is retired. [Verification instructions](reproduce.md) cover the prediction lock, exact score replay, 242 safeguards, public results and nine inherited historical test failures.
