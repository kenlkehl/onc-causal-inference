# What worked in the search for a treatment effect model

December 19, 2026 · Research branch `research/pfn-estimator-lab` · [Aggregate results](pfn_estimator_evidence_2026-12-19.zip)

**Keep the learned readers and the hybrid treatment estimator as research candidates. I would stop expanding the clinical text rules. I would also hold off on another large training run.** The biggest remaining problem is recovering the particular information that makes treatment benefit differ between patients. A model can estimate the study average quite well while missing most of that variation.

Three findings drive this recommendation.

1. **The estimator improved on the earlier PFN.** Across 36 new synthetic populations where both ran, its patient effect error was lower for binary outcomes, continuous outcomes and restricted mean survival time (RMST). It also lowered average effect error and the combined error of the two treatment arms.
2. **The input representation mattered enormously.** With the same estimator, binary personalization gain fell from 59% on structured inputs to 37% when some inputs were distributed over vector coordinates. Where those vectors were also noisy or incomplete, it was 12%.
3. **Learning features directly from text worked, with important limits.** A larger neural reader improved on a smaller one in all six development cancers. On eight separate cohorts, the smaller reader found a useful single modifier but missed almost all binary and RMST variation that depended on two or three measurements acting together. The larger reader's transfer test is unfinished.

All results are from synthetic data. The project's sealed benchmark was left alone. There is no evidence here that a particular patient would benefit from a treatment in clinical care.

## How to read the results

For each patient, the model predicts the expected outcome under each of two treatments. The difference is the conditional average treatment effect (CATE). The mean of these differences is the average treatment effect (ATE) for the query patients. For survival, predictions are the expected time alive up to a stated horizon. A treatment difference of 3% of a 365-day horizon means about 11 days.

**Personalization gain** measures how much patient-to-patient variation the model recovers. Subtract the study average from the predictions and separately from the true effects. Compare the resulting mean squared error with the error from giving everyone the same benefit. A gain of 0% means no improvement over a common effect, 100% means perfect recovery of the variation, and a negative gain means the variation the model added was harmful. This measure can look good even with the wrong average. We therefore also report CATE and ATE error.

The tables use root mean squared error. Binary errors are percentage points, continuous errors use each simulation's noise scale, and RMST errors are percentage points of the horizon. **Arm error** measures how closely both predictions match the patient's two underlying conditional means. **Calibration** compares predicted and true means in up to ten groups of predictions, separately for each arm. Arm 0 comes first. A constant prediction gets only one group, so calibration alone can favor less informative models.

## What I tried

| Approach | What I learned |
|---|---|
| Earlier PFN adaptations, MLPs fitted within a study, ridge, boosting and residual learners | Inferring an interaction from noisy responses is different from representing it in a neural network. A feature can look unimportant alone and be essential for adjustment in combination. |
| Explicit searches for pairs and triples, including Bayesian weighting, followed by joint regression | These can catch confounding missed by single-variable screening. Permitting very flexible effects also raises the chance of fitting noise. A thresholded search through every triple can still miss a smooth interaction. |
| A learned combination of statistical estimators | This was the most useful general candidate. A small network learns how to combine different estimates of the average prognosis, patient-specific prognosis, average benefit and variation in benefit. Regression and interaction search still do substantial work inside each study. |
| Phrase matching, numeric parsing, local vocabulary, sentence embeddings and neural readers of complete histories | The hand-built reader gave a useful comparison on synthetic notes. Its dependence on writer conventions makes it a poor foundation for discovering unnamed features. The learned reader takes raw note text and dates without a list of clinical concepts. |
| Learning from historical trials, matching notes to numeric histories, and learning a joint representation | Historical outcome supervision gave the richest measurements in these experiments. Giving the treatment model both notes and dated numeric measurements helped on the development cases. |
| Within-study selection, shrinkage and calibration | Changing the overall level of each arm could improve ATE on some designs. The shifts did little to recover missing variation. A more elaborate selection step gave negligible overall improvement on 444 additional simulations. |

The [statistical comparison](pfn_estimator_standalone_2026-12-18.md) illustrates the stakes. In a null-effect design, two binary characteristics jointly influenced prognosis and treatment. Their combination created an apparent benefit of 16.2 percentage points. Across 12 draws with 2,048 patients and 500 variables, a per-study neural fit estimated 16.9 points on average. An explicit interaction-aware adjustment estimated 1.1 points. Looking for the combination only after adjustment could leave most of the bias intact.

## Evidence from new mechanisms

The [frozen evaluation](pfn_estimator_confirmation_2026-12-18.md) used 48 independent populations, each with 384 new query patients. Context size and width were paired at 1,280 × 64, 2,048 × 500, 5,000 × 96 and 20,000 × 64. The 20,000 × 500 setting remains an open question. It crossed different measurement distributions, treatment assignment, baseline risks and treatment effects, including zero, constant and one-, two- and three-variable effects. Nonproportional survival distributions and arm-specific censoring were included.

Each population was measured twice. In the structured version the columns were shuffled. In the vector version 32 measurements were mixed together. Half the populations had an invertible rotation. In the others the vector observation process also included nonlinear distortion, missing data and noise. This is a controlled test of distributed representations. No text reader was involved.

| Endpoint | Input | Gain | CATE | ATE | Arm error | Calibration 0 / 1 |
|---|---|---:|---:|---:|---:|---:|
| Binary | Structured | 58.9% | 4.19 | 2.16 | 4.08 | 2.17 / 1.92 |
| Binary | Vector | 37.0% | 5.04 | 2.37 | 4.90 | 2.37 / 1.92 |
| Continuous | Structured | 77.6% | .423 | .107 | .396 | .142 / .131 |
| Continuous | Vector | 58.0% | .579 | .145 | .538 | .213 / .175 |
| RMST | Structured | 53.6% | 3.17 | 1.68 | 3.07 | 1.63 / 1.58 |
| RMST | Vector | 32.5% | 3.67 | 1.72 | 3.62 | 1.72 / 1.56 |

Each row covers 240 study conditions. The 1,440 conditions share 48 populations. Paired resampling of populations put the binary CATE penalty of the vector input at **0.85 points** with a 95% percentile range of 0.38 to 1.47. The analogous penalties were .155 continuous units (.105 to .217) and .50 points of the RMST horizon (.22 to .83).

**Averages conceal two failure modes.** With intact rotation, binary gain was 64.8% versus 68.1% for the paired table. With distorted inputs it was 11.9% versus 50.6%. The corresponding RMST gains were 61.2% versus 64.8% and 6.3% versus 43.3%. Even with the table, the model was much better on binary characteristics than on continuous characteristics whose effects depended on quartile combinations. Binary-outcome gain was 87.3% versus 5.9% in those two groups. The pooled result gives more weight to situations with greater true variation.

### How much did the hybrid improve on the earlier transformer?

The transformer comparison used the 36 populations with at most 5,000 context patients, with 180 matched conditions in each cell below. Each entry gives CATE error for **earlier PFN → hybrid**.

| Endpoint | Structured | Vector |
|---|---:|---:|
| Binary | 6.29 → 4.39 | 6.52 → 5.25 |
| Continuous | .752 → .416 | .827 → .589 |
| RMST | 4.36 → 3.36 | 4.54 → 3.82 |

All six paired 95% population resampling ranges for the difference in CATE error favored the hybrid. ATE and combined arm errors improved in all six comparisons. Individual arm calibration was more mixed. This compares particular trained models with different supervision and computational budgets. It does not settle how well a differently trained PFN could do. All required predictions were supported. One classical comparator produced a convergence warning. Excluding that case changed continuous vector gain from 58.00% to 58.03%.

## Can the model learn unnamed features from notes?

It can. A neural reader learns from every note's subwords and date. A second component learns which locally recurring sequences are informative, using patterns of use in the study's context. Users need not specify the findings to extract. The [larger reader](pfn_estimator_parallel_2026-12-19.md) learns which patient differences recur across two independent panels of simulated randomized trials. It keeps 80 shared measurements and up to 64 local ones. The compact reader keeps 64 shared and up to 64 local.

### Six development cancers

The table shows personalization gain. Each cell covers 30 scenarios on the same six groups of patients, with 4,096 context and 512 query patients per group. Repeated structured summaries were removed from the notes.

| What the estimator received | Binary | Continuous | RMST |
|---|---:|---:|---:|
| Compact learned text | 18.3% | 28.9% | 34.2% |
| Dated numeric observations alone | 2.2% | 5.2% | 11.6% |
| Compact text and numeric observations | 26.0% | 37.9% | 40.8% |
| Larger learned text | 27.0% | 44.6% | 46.0% |
| Original hybrid text reader | 35.2% | 52.8% | 43.3% |

Against compact text, the larger reader reduced CATE and combined arm error in **every cancer for every endpoint**. The direction held even after deleting sentences with the disease wording explicitly requested of the synthetic writers. ATE and calibration improvements were less consistent. The combined reader also benefited from [numeric histories](pfn_estimator_series_2026-12-19.md), though the same timing variables recurred across these designs. The figures cannot tell us which reader will transfer best.

I also tried training with no outcomes at all, using [agreement between the notes and the numeric record](pfn_estimator_paired_records_2026-12-19.md). In a diagnostic regression, the resulting representation explained about 22% of the variation in common measurements and almost none of the cancer-specific variation. A [joint projection learned using trial responses](pfn_estimator_joined_2026-12-19.md) reached 89% and 69%. This diagnostic lets the evaluator fit against hidden clinical variables. It measures what can be decoded from a representation. The treatment model has to discover for itself what matters. The treatment comparisons for these two variants were interrupted.

### Eight additional cohorts with new patients and treatment rules

The [completed transfer study](pfn_estimator_new_patients_2026-12-19.md) used the **compact** reader. Each cohort supplied 1,200 context and 288 query patients. The patients and mechanisms were new, while the five cancers and synthetic writers were familiar. These settings differ from the six-cancer exercise. Comparing their percentages directly would mix sample size, law and patient changes with reader performance.

| Endpoint | Gain | CATE | ATE | Arm error | Calibration 0 / 1 |
|---|---:|---:|---:|---:|---:|
| Binary | 8.0% | 9.95 | 2.90 | 7.12 | 2.96 / 2.81 |
| Continuous | 23.6% | .526 | .079 | .376 | .113 / .112 |
| RMST | 13.8% | 9.58 | 2.61 | 6.89 | 2.53 / 2.70 |

For binary outcomes, gain was 32% for one modifier, 0.02% for pairs and 0.14% for triples. The corresponding triple gains were 10% for continuous outcomes and 1.6% for RMST. With the original recorded clinical measurements, the same estimator reached 24%, 63% and 24% for triples. The variables could be absent from the notes, spread across several coordinates or too hard to discover from the outcomes. The performance gap combines those problems.

The original reader with hand-built text processing achieved 14%, 43% and 13% overall on this panel. It remains a useful benchmark. Its dependence on synthetic writing conventions and the [decimal parsing failure in a stress test](pfn_estimator_decimal_2026-12-19.md) are reasons to limit further work on matching phrases. The learned reader also has calibration problems. Its two binary slopes were .77 and .90, consistent with excessive spread in the risk predictions. Good ATE performance alone would have concealed that.

## How far can this generalize?

* **There is a statistical limit even with an excellent algorithm.** In a [calculated example](pfn_estimator_sign_recovery_2026-12-19.md) with 20,000 randomized patients, 500 independent binary traits and a hidden triple giving ±5 percentage points of benefit, the best possible average gain is about 90–92% with perfect measurement. It falls to 12–13% if each trait is independently misread 5% of the time, and about 0.1% at 10%. The calculation even gives the learner the order and magnitude. These error rates are hypothetical. The readers’ actual error rates are unknown. [Explore the calculation](interaction_limits.html).
* **Model selection has limited ability to recover lost information.** On [twelve new draws of 37 public development designs](pfn_estimator_factual_choice_2026-12-19.md), using held-out factual outcomes to blend in a linear alternative moved binary CATE error from 7.71 to 7.68 points. The paired interval included no change. Continuous error was essentially unchanged. Shifting each arm toward a cross-fitted population estimate helped on some [exploratory examples](pfn_estimator_mean_adjustment_2026-12-19.md) and hurt on others.
* **No clinical claim follows from this comparison.** If notes conceal a common cause of treatment and outcome, an accurate factual predictor can mistake confounding for benefit. [Two different causal explanations can yield the same observed data](pfn_estimator_measurement_2026-12-18.md). Follow-up support and the censoring assumptions matter separately for RMST.

## What the models knew

The [new training procedure](pfn_estimator_training_2026-12-18.md) fits using one observed arm and outcome per patient per task. Separate randomized response samples teach the combination model. The larger text reader used thousands of distinct simulated trials on the same historical patients. This supplies unusually rich supervision that a hospital with one observed treatment per patient would lack.

At prediction, the estimator gets pretreatment inputs, actual treatments and outcomes of context patients, endpoint information, and any required follow-up data. It receives no causal formula, true propensity, modifier list, unobserved outcome or query label. The simulator's truth was used for development diagnostics, design selection and scoring frozen predictions. The older PFN comparator had previously trained on synthetic truth. No sealed studies were used for selection.

## Closeout and recommendation

I stopped the local experiments on December 19. All workers exited. The independent 48-population comparison and eight-cohort text study are complete. The six reserved cancer cohorts reached 2,915 of 3,456 planned study-model evaluations. The larger reader's 22-cohort transfer comparison, writer-shift study, extended sample-size and high-dimensional sweeps, and additional calibration and combination experiments were unfinished. Their partial scores are excluded.

**If work resumes, the first decision should be whether the larger reader really transfers.** The [22-cohort design](pfn_estimator_transport_2026-12-19.md) changes the important variables and holds out an entire cohort from each treatment fit. It can distinguish the value of learned text, dated numeric histories and routine structured variables. Require improvements on patient effects, check the averages and each arm, and inspect the estimates on true nulls. I would make that comparison before committing to large-scale training.

The [compact model](../research_models/learned_history/README.md), [larger candidate](../research_models/learned_history_large/README.md) and [numeric reader](../research_models/learned_series/README.md) are saved on this branch. Both text models passed [offline CPU inference checks](pfn_estimator_portable_2026-12-19.md) for all three endpoints. They are research candidates. No production model was replaced.
