# Round 7 decision on UnifiedCausalPipelineV35

24 December 2026 · Synthetic comparison complete, checked and retired · [Paired results by draw](compare.html) · [Decision record](results/summary.json) · [Error analysis](interpretation.md)

**Keep the corrected V3.5 reference as the research default. Leave the six new options opt-in.** The candidate reduced both primary losses, and both methods correctly withheld estimates on all ten studies with structural gaps. Both failed every public test of robustness to irrelevant columns. That failure alone blocks promotion under the [protocol](protocol.md). The more consequential practical problem is residual bias. Even with the candidate, 7 of 15 intervals on true nulls excluded zero. Neither method has demonstrated reliable uncertainty or individual treatment effects for clinical use.

## What improved

The [independent generator](design.md) supplied ten scenarios from eight families, each with five draws of 1,200 context and 300 query patients. Every eligible pair released without an advisory. We divided loss by the scenario's outcome scale, averaged draws within a scenario and weighted scenarios equally. The difference is candidate minus reference. Negative favors the candidate.

| Measure | Pairs | Reference | Candidate | Difference | Paired Monte Carlo SE | Lower error |
|---|---:|---:|---:|---:|---:|---:|
| Absolute population average treatment effect (ATE) error, six identifiable multimodal scenarios | 30/30 | .07648 | .06026 | −.01622 | .00158 | 20/30 |
| Root mean squared error of query conditional effects (PEHE), three powered multimodal scenarios | 15/15 | .30345 | .27773 | −.02573 | .00431 | 9/15 |
| Separate tabular controls, absolute ATE error | 10/10 | .07083 | .06981 | −.00103 | .00076 | 5/10 |
| Separate tabular controls, PEHE | 10/10 | .14507 | .12415 | −.02092 | .00883 | 9/10 |

The primary reductions were **21.2% and 8.5%**. Monte Carlo SEs describe sampling variation for these fixed laws. With five draws per law they are themselves uncertain. They say little about different mechanisms. Power here uses an oracle direction that the learner has to discover. The outcome scale is one for binary outcomes, the horizon for restricted mean survival time (RMST), and the response SD under equal randomization for continuous outcomes.

| Scenario | ATE error, reference → candidate | Paired change SD | PEHE, reference → candidate | Interval hits out of 5 |
|---|---:|---:|---:|---:|
| Dexterity, binary null | .1067 → .0817 | .0170 | .1067 → .0819 | 0 → 2 |
| Repletion, continuous null | .0585 → .0563 | .0058 | .0585 → .0563 | 4 → 4 |
| Endurance, powered continuous | .2375 → .1697 | .0084 | .5582 → .4797 | 0 → 1 |
| Transfers shared, powered binary | .0170 → .0159 | .0064 | .1996 → .1929 | 5 → 5 |
| Swallow extended, powered RMST | .0162 → .0156 | .0017 | .1525 → .1606 | 5 → 5 |
| Jaw, weak binary | .0230 → .0224 | .0040 | .0394 → .0421 | 5 → 5 |
| Burden, tabular null | .1118 → .1088 | — | .1118 → .1088 | 2 → 2 |
| Pattern, tabular heterogeneity | .0299 → .0308 | — | .1783 → .1395 | 5 → 5 |

The SD column concerns paired changes in the primary ATE loss. See the [absolute results](results/cells.csv), [paired changes](results/paired.csv), [means in original units](results/laws.csv) and [full dispersion and gate calculations](results/summary.json).

- **Population error fell in all six primary scenarios.** Endurance contributed about 70% of the net improvement and Dexterity another 26%. Omitting one scenario at a time left changes from −.01936 to −.00591. The average signed scaled error moved from −.0123 to −.0065, while scaled RMSE fell from .1114 to .0833. Opposite signs across scenarios hide large local biases.
- **The conditional effect advantage depends on Endurance.** Leaving it out gave +.00068. Endurance improved on 5/5 draws, Transfers shared on 4/5 and Swallow extended on 0/5. On Swallow the mean error rose from 41.19 to 43.36 days. Both methods beat their own constant ATE on all 15 powered draws. The candidate still produced only 29%, 36% and 64% of the true effect SD on average in Endurance, Transfers and Swallow respectively. The [error analysis](interpretation.md) separates level, spread and alignment.
- **Better error can coexist with the wrong sign.** In Endurance the true mean benefit was +8.97 meters. Estimates averaged −5.26 and −1.20 meters. The candidate was negative in four draws. The mean product of outcome-model and weighting errors improved from −15.22 to −10.39 meters but remained large. This is an [algebraic diagnostic](diagnostics.md). It does not identify which option caused the improvement.

## What still blocks use

**Intervals.** Nominal 95% population intervals covered 19 → 22 of the 30 identifiable multimodal draws, 7 → 7 of 10 controls and 26 → 29 of 40 overall. Mean scaled width across all 40 increased from .1547 to .1579. All three gains came from Dexterity and Endurance. There were no lost hits. Of the 15 nulls, 6 → 8 intervals included zero. Both methods opened the heterogeneity gate once on the same null. Six candidate null misses occurred with flat predictions. Tightening the heterogeneity gate alone cannot fix this problem.

**Noise.** Eleven of twelve [decision criteria](results/summary.json) passed. The sole formal veto was the [public check](probes.md). Adding 200 irrelevant columns increased median PEHE by about 60% in each method. Both exceeded the allowed 25% increase on 5/5 seeds and passed the other eight checks. In the separate [128-fit width study](width.md), sparse products improved substantially, but adding 160 irrelevant columns to a dense effect increased candidate PEHE from .3989 to .5910. The public failures were known before opening the independent generator. They did not change the candidate.

**Support.** Both methods withheld 5/5 Transfers policy and 5/5 Swallow limited estimates, covered the compatible ranges in all ten, and released the 40 identifiable cases. Each correctly flagged all 335 treatment and 371 follow-up failures and left 14,294 supported queries clear. Their empirical completion ranges averaged 1.000 versus .218 in width for Transfers and 302.47 versus 26.93 days for Swallow. These bounds are broad and have no nominal population coverage guarantee. Both gaps were defined by simple observed categories. The candidate's added screens never triggered here. In [harder public examples](development.md) the candidate missed 48 unsupported patients and falsely warned 89. A negative screen does not establish identification.

## What actually ran

**Runtime.** All 100 initial attempts succeeded in 12 slots. From the first recorded job start to the last job finish was 5,380.70 seconds, or 89 minutes 41 seconds. The time around `fit_predict` summed to 30,479.76 seconds for 50 reference jobs and 30,623.48 seconds for 50 challenger jobs, about 17.0 worker-hours together. The observed 0.47% difference includes contention and scheduling. These are overlapping elapsed times. They do not measure processor time or establish an intrinsic speed difference. See the [job records](evidence/jobs.json) and [verification instructions](verify.md).

The [selected bundle](selection.md) adds phrase adjustment and transfer, sparse assignment and effect models, and joint treatment and follow-up screens to both methods' common foundation. Both used CPU, seed zero, five folds, frozen TinyOncBERT and neural numeric processing where applicable. There was no encoder retraining, SPLADE or multiple-instance learning in either method. [The implementation guide](using_v35.md) gives the exact switches.

Both methods used neural text and prepared numeric inputs on all 40 multimodal cases. Five early follow-up exits per method occurred before outer training. Across the candidate's 175 fitted phrase folds, there were **zero recorded transfers** on outer validation or query rows. Phrase assignment received positive average weight above 10⁻⁸ on 29 of 30 identifiable multimodal draws. The sparse effect and assignment models exceeded that threshold on 37 and 36 of the 40 identifiable draws. No forest failed. Every root fallback was a documented support exit. These are bundled comparisons. There is no basis for attributing gains to phrase transfer, changing the encoder, or crediting the extra screens.

## What changed in the worktree

- Both methods received [shared repairs](repairs.md), including query-batch dependence, treatment reversal, sparse-arm suppression, fold-specific clipping, false gate openings from fold offsets, outcome units and silent causal-forest failures. [Nested cross-fitting](auxiliary.md) closed paths by which held-out labels could influence their own internal training residuals. [RMST fixes](estimands.md) addressed support cells, survival models and targeting. The trial does not separately measure any of these changes against the starting implementation.
- [Independent review](code_review.md) found and tested estimator and scorer defects. The [selection record](selection.md) discloses 216 exploratory fits, of which 180 retain only summaries and identifiers. The [public development result](development.md) was substantially more favorable than the independent one. Different scenarios preclude a direct estimate of optimism.
- The [preflight](preflight.md) documents the lock at `70d2350a`, disclosure at `0872ac6f` and launch at `96b850d2`. All 100 workers completed on the first attempt. Predictions were committed at `af2cefd2` before scores at `03a665c1`. The [separate calculation](independent.json) matched every decision. Shared operating-system access limits what this process proves. The [generator review](honesty.md) also identifies simple language cues, repeated templates and a narrow range of effect modifiers.
- The suite is retired. [Legacy diagnostic compatibility](legacy.md) and [discrete support corrections](support_order.md) were specified before disclosure and applied **after** scoring at `9d81748b` and `fb99b854`. The latter can change support decisions. No independent estimates were regenerated with these changes. The [selected regression checks](regression.md) found nine inherited historical failures and one GPU skip.

## Where to focus next

1. Make the next research question whether training-only adjustment can reduce the residual product and restore null coverage without harming the powered scenarios. Test this on freshly designed interactions and additive controls. The observed bias is too large to treat as a variance-only problem.
2. Require stability when irrelevant variables are added to the same patients. Separate dense effects, sparse products, nulls and proxy variables. Keep the existing noise threshold.
3. Test the individual additions separately before choosing another bundle. Include a genuine vocabulary shift and harder supported versus unsupported pairs. Reserve another independent panel for confirmation. All Round 7 outcomes are now exposed.

For reproduction, run `~/thisenv/bin/python -I -B scripts/swarm/verify_round7.py --recount --also-public` from the lab root. This replays the committed evidence without fitting.

## Audit addendum · 25 December 2026 UTC

[The follow-up review](../round7_response/report.md) distinguishes the scored snapshot, later repairs and fresh development checks. It addresses the eleven findings of Gemini's review. The [working reference guide](pipeline.md) gives the branch configuration. The [replay instructions](verify.md) explain the scope of verification.

* **Evidence is concentrated.** One scenario accounted for more than the entire net improvement in the primary conditional loss. Endurance still had the wrong sign in four of five candidate estimates. The nominal intervals missed seven of fifteen candidate nulls. The noise criterion failed for both models. The six options stay off.
* **The benchmark has limits.** The independent evaluation used recurring words across writing styles, partly shared phrasing, well-separated numeric ranges, regular documentation and two simple categorical support gaps. It tested neither native encounter-code histories nor missing-note patterns, general semantic transfer, or comprehensive support detection.
* **Repairs after scoring.** The branch now includes further discrete support fixes and revisions to experimental text, follow-up and sparse predictors. The [public maintenance comparison](maintenance/README.md) and follow-up development checks use exposed studies only. Neither changes the independent scores or provides a new independent estimate for the current code.
