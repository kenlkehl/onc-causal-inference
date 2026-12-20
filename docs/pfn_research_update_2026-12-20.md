# What the model can learn from an oncology chart

Research update for December 19–20, 2026 · Updated December 20 at 12:18 p.m. Eastern · Synthetic studies

**I would keep the hybrid estimator, the learned text reader and the PFN’s numeric pathway. I would hold off on a large training run.** The most useful improvement came from preserving the measurements in a chart and how they changed over time. The main risk is drawing a treatment conclusion from differences in who received treatment. Even with no true treatment effect, the model using notes produced average-effect errors of about eight percentage points in a difficult set of binary studies.

The evidence also changes how I would design the foundation model. I would give the estimator access to separate learned measurements alongside a general patient embedding. It should be possible to learn those measurements from dated records without an investigator specifying the relevant clinical variables for every new treatment question.

**The strongest warning came from a correction that looked sensible on paper.** When the same three-way interaction affected both prescribing and prognosis, two regressions missed it together. Using their errors to recalibrate treatment benefit turned an average-effect error of 0.73 percentage points into 12.11 in a binary simulation with zero true benefit. I would test every proposed adjustment in selectively treated populations with zero true benefit before adopting it.

## How the candidate works

A convolutional neural network reads the sequence of words and dates in the notes. A second pathway from the earlier PFN uses TinyOncBERT to read the language around each number. It passes the measured amount separately to an attention layer. When available, another reader uses the dated structured measurements. A model can learn that a number belongs with similar observations at other visits and estimate how those values are changing.

For a new study, the [hybrid](pfn_estimator_training_2026-12-18.md) fits 14 candidate regressions to the patients with observed treatments and outcomes. A small network trained across earlier studies learns how to combine them. It can weight estimates of average prognosis, individual prognosis, average benefit and variation in benefit differently. The regression models handle most of the fitting in a new study. How much the learned combination adds once the clinical features are held fixed remains an open question.

## What got better?

I compared the same treatment estimator on six development cancer populations. Each study had 4,096 patients with observed outcomes and 512 separate patients for prediction. I tested five treatment mechanisms per population and outcome. The same people recur across questions.

| Outcome and information supplied | CATE error | ATE error | Arm error | Calibration 0 / 1 | Variation recovered |
|---|---:|---:|---:|---:|---:|
| Binary · notes | 7.00 | 2.00 | 10.22 | 2.30 / 2.15 | 27% |
| Binary · notes with numeric attention | 6.81 | 2.02 | 9.45 | 2.26 / 1.97 | 31% |
| Binary · both plus dated measurements | **6.64** | 2.00 | **9.43** | 2.18 / 1.97 | **35%** |
| Continuous · notes | .228 | .063 | .464 | .082 / .079 | 45% |
| Continuous · notes with numeric attention | .217 | .057 | .422 | .074 / .072 | 49% |
| Continuous · both plus dated measurements | **.216** | **.055** | **.418** | .074 / .070 | **50%** |
| RMST · notes | 7.56 | 1.64 | 9.09 | 2.35 / 2.36 | 46% |
| RMST · notes with numeric attention | 7.28 | **1.59** | 8.41 | 2.27 / 2.31 | 50% |
| RMST · both plus dated measurements | **7.19** | 1.63 | **8.36** | 2.30 / 2.34 | **51%** |

CATE is the difference between a patient’s expected outcomes under the two treatments. ATE is its average across the prediction patients. Arm error pools errors in the two expected outcomes. Calibration compares predicted and true means in groups of patients with similar predictions in each arm. Errors are root mean squares. The units are percentage points for binary outcomes, noise standard deviations for continuous outcomes and percent of the follow-up horizon for restricted mean survival time (RMST). An RMST error of 7.19% corresponds to about 26 days at a one-year horizon.

How much better is this than assuming zero treatment effect for everyone? In these development studies, the model with all three inputs reduced CATE root mean squared error by **22% for binary outcomes, 33% for continuous outcomes and 38% for RMST**. Some of that improvement came from estimating the study average. The [results spreadsheet](pfn_research_update_2026-12-20.csv) includes both treatment arms separately, the zero-effect comparison and the study arm averages. Blank cells indicate metrics omitted from that comparison.

**Variation recovered** asks how much the model reduces squared error relative to assigning everyone the same effect, after centering predictions and true effects within each study. The model can estimate average benefit accurately while missing most patient differences. A small grouped calibration error can coexist with large errors for individuals.

I repeated the [numeric comparison](pfn_numeric_scale_2026-12-19.md) with the additional amount input hidden, leaving the text and number positions intact. In binary studies CATE error was 7.03 and arm error 10.31. The actual values accounted for most of the improvement.

## Did it work when the treatment question changed?

On [22 additional synthetic cohorts](pfn_temporal_transfer_2026-12-20.md), I made outcomes depend on features such as a period of unusually high values or the difference between recent and longer-term measurements. These cohorts contained 18,989 people across six cancer families. They were separate from reader training and the six development populations, though earlier experiments had used them. Average binary risks ranged from 10% to 84% and average treatment effects from −17 to +10 percentage points.

Adding explicit estimates of level, trend, curvature and scatter to the learned notes and structured representations reduced CATE error in all 18 cancer-family and outcome comparisons. With notes alone, inferring trajectories from the values in the text also helped. Binary CATE error fell from 7.28 to 6.69 points, continuous from .426 to .362 and RMST from 6.78 to 6.08. **Calibration needs its own check.** With both input sources, binary arm prediction became more accurate but pooled calibration error rose from 3.22 to 3.40 points.

## Should the model choose different weights for each patient?

A [new version](pfn_patient_adjustment_2026-12-20.md) sees how much the 14 methods disagree for each person. For example, it can rely less on a regression that gives an unusually large treatment effect for just one patient. I compared it with a network that can change the weights only once for the whole study.

Across 1,024 new simulated studies from the same source used for training, each with 768 randomized assessment patients, patient-specific weights reduced squared error for both arm predictions, individual benefit and average benefit. The estimated improvement in individual benefit was about 2.8 standard errors above zero across outcomes. Evidence was weaker within each outcome. Accuracy of the two arm averages did not improve. This comparison needed only one observed outcome per randomized patient.

The test on seven earlier collections with different clinical mechanisms was still running at the cutoff. I would retain patient-specific weights as a candidate until that comparison shows whether the improvement transfers.

## Why is individual treatment benefit still hard?

**Information can be lost at two different stages.** The reader may fail to retain a fact. Or the fact may be present, distributed across many dimensions, and the treatment study may be too small to identify the right combination.

In the six development populations a diagnostic told which three clinical factors to recover could reconstruct about 61% of the variation in their product. The treatment estimator had to discover those factors. With the numeric notes reader it recovered approximately 0%, 4% and 7% of the corresponding benefit variation for binary, continuous and RMST outcomes.

I separated those two problems in a [randomized binary experiment](pfn_linked_directions_2026-12-20.md). Each trial had 20,480 participants and 3,072 additional patients. The true treatment effect depended on an unknown combination of three measured signs. A search over all products of up to three measurements gave the following results.

| How the same underlying information was supplied | Benefit variation recovered |
|---|---:|
| Separate estimates of 216 measurements from notes | 39% |
| The same estimates mixed by an invertible rotation | About 0% |
| Mixed vector plus a map learned from 512 linked historical records | 27% |
| Mixed vector plus a map learned from 4,096 linked records | 38% |
| Same experiment after breaking the patient links | About 0% |
| General whole-text embedding with amounts, mapped using 4,096 links | About 0% |

The map was fitted to paired notes and structured measurements without using treatment outcomes. It could undo an artificial mixing of well-preserved features. A linear map from the general embedding recovered the underlying measurements too poorly to give the same result. This experiment was especially favorable because the linked records measured exactly the quantities used by the simulator.

I also tried to [recover the original measurements](pfn_blind_recovery_2026-12-20.md) using only how features varied together in the new study. That worked well for a small artificial table with distinct yes-or-no variables. For the 216 measurements inferred from notes, even the best of three methods recovered only 1.3% of benefit variation in the three-way experiment. Pairing historical notes with measurements looks much more promising.

Even separate measurements leave a statistical problem. Searching [three possible cutoffs per measurement](pfn_learning_cutoffs_2026-12-20.md) raised recovery from 3% to 30% when the true cutoffs moved away from the median. At a five-percentage-point effect coefficient, recovery was only 5%. Most of the aggregate gain came from larger effects. When the relevant trajectory summaries changed, recovery was under 4%.

The [mathematical analysis](pfn_unknown_direction_2026-12-20.md) explains why scale alone can disappoint. In one deliberately simple randomized binary model, the only unknown is a direction spread uniformly across 500 Gaussian features. At 20,000 patients and a five-point standard deviation in benefit, the upper bound on average recovery was 9.13% even with perfect retention of the information. This is specific to that family of problems. Historical information that identifies relevant directions changes the bound. The [interactive calculation](pfn_direction_limits.html) lets you vary these assumptions.

## The largest concern is confounding

I simulated selective prescribing and **zero treatment effect**. The same pair or triple of patient characteristics influenced prognosis and treatment. Across 48 [difficult conditions](pfn_treatment_cells_2026-12-20.md) per outcome, the errors in the estimated average effect were substantial.

| Method | Binary | Continuous | RMST |
|---|---:|---:|---:|
| Unadjusted | 12.38 | .682 | 12.74 |
| Hybrid using notes | 7.96 | .467 | 9.13 |
| Hybrid using directly recorded variables | 4.27 | .273 | 4.29 |
| Balance on predictors of prescribing using notes | 9.70 | .544 | 10.11 |
| Same balancing method with directly recorded variables | 3.50 | .158 | 2.72 |

In those same studies I tried a [second regression](pfn_prescription_update_2026-12-20.md) to correct errors in prognosis using the features that predicted treatment. With the original structured measurements, it reduced binary ATE error from 4.27 to 2.81 points. With features learned from the notes, the error **increased from 7.96 to 9.23**. The same reversal occurred for continuous outcomes and RMST. An adjustment that succeeds with measured confounders can fail with their learned proxies.

### What does better documentation buy us?

In a [separate linkage experiment](pfn_linked_calibration_2026-12-20.md), obtaining richer data for a random quarter of 20,480 people reduced binary ATE error from 4.37 to .83 points when the additional measurements captured treatment selection. The error in differences between patients stayed at 6.22. When the linked summaries missed the important information, ATE error changed from 7.69 to 8.02. I would prioritize measuring why a treatment was chosen and checking that those facts survive encoding.

I also tested [uneven documentation](pfn_linked_calibration_2026-12-20.md#what-changed-for-individual-patients). Half the patients had only a quarter of measurement types retained on average. After correcting the study average using linked records, a learned combination reduced CATE error from 7.13 to 6.88 points. **Patients with more complete records received 93% of the additional reduction in squared error.** Their CATE error fell from 6.35 to 5.81. Among patients with sparse records it barely changed, from 7.84 to 7.80. I would report these groups separately.

### Why can a correction create an effect?

In [24 new synthetic populations](pfn_calibrating_contrasts_2026-12-20.md) I tried recalibrating treatment effects with two additional predictions for each study patient. One estimated how likely the patient was to receive treatment. The other estimated the expected outcome under the study’s prescribing pattern. Each was fitted on other patients. The proposed correction looked for a relationship between what remained unexplained in treatment and in outcome.

The problem is that both regressions can miss the same feature. Imagine that three features together predict both who gets the drug and who does well anyway. Among patients whose chance of treatment the model underestimates, it may also underestimate their untreated prognosis. That pattern can look like a treatment benefit even if the drug does nothing.

Six of the new populations had that three-way pattern. In their **zero-effect binary studies**, average-effect errors in percentage points were as follows.

| Input and assignment | Hybrid | After recalibration |
|---|---:|---:|
| Separate variables, randomized | .68 | .78 |
| Separate variables, selective | .73 | 12.11 |
| Same variables mixed together, selective | 11.41 | 11.81 |

I could use the simulator after prediction to measure how much the two regressions erred together. In the middle row that component alone had a root mean square of 11.66 points in the fitted constant effect. In the randomized row it was about .04. Across all 24 new populations the correction worsened CATE error for all three outcomes with either representation. I would leave it out. The last row also shows how badly the original hybrid can fail once the useful variables are mixed together.

Another [experiment with 500 features](pfn_interaction_adjustment_2026-12-20.md) exposed a problem in how the search compared possible interactions. One method could report arbitrarily small probabilities. The other used 511 simulations and could go no lower than 1/512. Treating smaller values as tied and using the stronger treatment association to break the tie reduced binary ATE error from 8.24 to 5.67 points for a shared pair at 20,000 patients. This was a retrospective calculation of an unbounded average. It left the three-way results unchanged. [Estimating shared variation directly](pfn_shared_variation_2026-12-20.md) and [learning the interaction twice](pfn_repeated_directions_2026-12-20.md) also helped on some artificial vectors. Both performed worse than the hybrid on the synthetic notes.

### How does baseline risk affect absolute benefit?

For binary outcomes I would keep [structural modifier labels separate from absolute benefit](pfn_absolute_risk_2026-12-20.md). A common risk ratio of .8 gives two points of absolute reduction at 10% baseline risk and ten points at 50%. A predictor of baseline risk can therefore help predict absolute benefit without changing the risk ratio. Smoothing the relationship to baseline risk improved CATE error from 4.13 to 2.91 under a common risk ratio but worsened it from 6.82 to 8.99 with a true abrupt change. I would allow both relationships.

## What could we check with observed outcomes alone?

A [randomized evaluation](pfn_randomized_audit_2026-12-19.md) estimated **which of two frozen models had lower squared error** from each patient’s one observed outcome. It used treatment probabilities known by design. In repeated simulated trials of about 500 people, comparing an earlier hybrid with the two study arm averages, it picked the better binary CATE predictor 71% of the time. For the average effect it was right 68% of the time. For differences in benefit among patients it was right only 60% of the time.

I would use this test in an independent randomized dataset and check how small a difference it could detect before interpreting a close result. These simulations had complete follow-up. Selective treatment in real records introduces the additional problem of confounding.

## What the model knew, and what remains open

For study patients the estimators received pretreatment histories, observed treatment, the observed response and applicable follow-up information. New patients contributed pretreatment information alone. They received no predictors’ true roles, causal formula or pair of potential outcomes. The simulator supplied truth for scoring. Some diagnostics explicitly received factor identities to measure what the representations retained.

**There is still substantial dependence on the simulated history of training questions.** The [large reader](pfn_estimator_parallel_2026-12-19.md) learned from repeated randomized questions on 84,945 historical people. Each contributed one observed arm per question, but could appear in thousands of questions. In a [controlled removal experiment](pfn_historical_variable_overlap_2026-12-20.md), excluding measurement-related variables from the historical questions reduced recovery of hemoglobin from 88% to 40% and weight change from 76% to 18%, even with the numeric input present. The reader can learn to ignore information that historical tasks never reward.

The [kidney and melanoma study](pfn_reserved_histories_2026-12-19.md) is the next check. It includes 10,240 people, with two independent draws of treatments and outcomes on the same histories. I excluded ovarian cancer from the primary comparison after finding that 4,898 of 5,120 proposed patients had appeared in earlier exploratory work. The first draw finished and the second was running at this cutoff. I had not examined their scores. A [matched comparison](pfn_same_reader_2026-12-20.md) with simpler treatment regressions was also running. The additional numeric reader comparison was in progress. I excluded unfinished results from the conclusions. A [one-, eight- and 64-response training comparison](pfn_training_exposure_2026-12-20.md) passed a short software pilot. Its full training had not started.

All findings here are exploratory. The sealed benchmark was untouched. The [offline research model](pfn_numeric_archive_2026-12-20.md) ran on CPU for all three outcomes. Its fictional examples check the software. Clinical accuracy, reliable individual treatment recommendations and generalization to real documentation remain unestablished.
