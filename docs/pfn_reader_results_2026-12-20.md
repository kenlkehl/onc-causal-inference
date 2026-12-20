# Which parts of the treatment model earned their place?

December 20, 2026 · [Research summary](pfn_research_update_2026-12-20.md) · [Interactive results](pfn_reader_evidence.html) · [Selected comparisons](pfn_research_update_2026-12-20.csv) · [Aggregate results and protocols](pfn_reader_evidence_2026-12-20.zip)

**The hybrid treatment estimator improved predictions even when simpler methods had the same learned features.** The evidence for adding a numeric reader depends on the available records. I would use it for notes alone and keep the simpler notes-plus-series model as the multimodal reference. The largest unresolved problem is recovering treatment differences that depend jointly on several features.

## Who was evaluated?

The [primary study](pfn_reserved_histories_2026-12-19.md) reserved 5,120 synthetic patients with kidney cancer and 5,120 with melanoma. Each simulated study supplied one treatment and one observed outcome or follow-up record for each of 4,096 patients. The estimator predicted both arm means for the remaining 1,024 from their pretreatment records alone. No prediction used the true outcome equation, treatment probabilities, causal roles or counterfactual labels.

We tested ten mechanisms with four parameter draws in each cancer. Each of the resulting 80 designs had two assignment policies and three outcomes, giving 480 conditions per repetition. Every survival condition met the follow-up support rule in both repetitions. The second set of assignments and observations was independently drawn on the same histories using the same mechanisms. The sample size for assessing generalization to a new cancer remains two. The sealed benchmark was untouched.

The reader comparison uses the first draw, as planned. The [separate estimator comparison](pfn_same_reader_2026-12-20.md) uses both draws. This distinction accounts for small differences between the two sets of estimates.

**How to read the tables.** CATE error measures the accuracy of each patient's expected treatment difference. ATE error measures the accuracy of the mean difference among the prediction patients. Arm error pools prediction error under each treatment. Calibration compares mean predictions to the corresponding true arm means within up to ten groups of similar predictions, keeping ties together. A constant forecast gets one group. All errors are root mean squares. Units are percentage points for binary outcomes, noise standard deviations for continuous outcomes and percent of the restriction horizon for restricted mean survival time (RMST). Variation recovered is the reduction in squared error for treatment differences after subtracting the study average, relative to predicting no differences between patients.

## Which inputs helped?

Here “numbers” means a separate pathway that links each quantity mentioned in the notes to the surrounding language. “Series” means a separate history of dated measurements. All rows use the same hybrid estimator on the same 160 primary conditions per outcome. The last row for each outcome supplies the original 78 documented fields in shuffled order. It is a comparison with unusually rich information.

| Outcome and input | CATE | ATE | Arm | Calibration 0 / 1 | Variation recovered |
|---|---:|---:|---:|---:|---:|
| Binary · notes | 6.83 | 3.14 | 10.81 | 3.02 / 3.09 | 16.8% |
| Binary · notes + numbers | 6.79 | 3.09 | 10.62 | 2.98 / 3.04 | 17.4% |
| Binary · notes + series | 6.44 | 2.60 | 9.98 | 2.90 / 2.92 | 21.4% |
| Binary · notes + numbers + series | 6.51 | 2.64 | 9.98 | 2.93 / 2.93 | 20.0% |
| Binary · documented fields | 5.99 | 2.51 | 8.44 | 3.06 / 2.93 | 33.2% |
| Continuous · notes | .407 | .217 | .757 | .156 / .195 | 17.2% |
| Continuous · notes + numbers | .400 | .208 | .738 | .147 / .188 | 18.6% |
| Continuous · notes + series | .364 | .154 | .651 | .137 / .160 | 23.9% |
| Continuous · notes + numbers + series | .362 | .155 | .646 | .134 / .160 | 25.2% |
| Continuous · documented fields | .315 | .134 | .513 | .136 / .143 | 42.9% |
| RMST · notes | 6.44 | 3.30 | 10.89 | 2.64 / 2.94 | 22.4% |
| RMST · notes + numbers | 6.32 | 3.15 | 10.65 | 2.63 / 2.86 | 23.8% |
| RMST · notes + series | 5.82 | 2.37 | 9.58 | 2.56 / 2.55 | 28.1% |
| RMST · notes + numbers + series | 5.84 | 2.34 | 9.57 | 2.53 / 2.49 | 27.4% |
| RMST · documented fields | 5.11 | 2.09 | 7.84 | 2.54 / 2.59 | 44.8% |

Adding numbers to notes improved arm prediction in all six cancer–outcome comparisons. Most of the continuous and RMST CATE gain came from melanoma. Kidney CATE error changed from .421 to .422 and 6.14 to 6.15 respectively. In zero-effect RMST studies, spurious differences between patients grew from .87 to 1.40 percent of the horizon. I would keep numeric attention available for text, with further checks before adopting it as a universal default.

Adding numbers when series were already available worsened binary CATE in both cancers. It also increased spurious variation on zero-effect studies for all three outcomes. The full multimodal candidate did not meet the prespecified replacement criteria. In contrast, adding series to notes with numbers improved CATE for every outcome. In a [sensitivity analysis](pfn_study_mix_2026-12-20.md), shifting up to ten percentage points of the mechanism mix against that last comparison using one draw still favored including the series on the other draw, in both directions.

## What does the hybrid add on identical inputs?

We held the reader fixed at 224 features for text with numbers or 288 with the series. Five alternatives used the same patients, treatments, outcomes and features. The table gives CATE RMSE over both draws for the 288-feature comparison.

| Treatment estimator | Binary | Continuous | RMST |
|---|---:|---:|---:|
| Study arm means | 8.18 | .507 | 7.92 |
| Separate boosted regressions or Cox models by arm | 9.22 | .581 | 9.20 |
| Ridge R-learner | 7.74 | .454 | 7.10 |
| Sparse adjustment with constant benefit | 7.55 | .445 | 7.02 |
| Sparse adjustment with weighted candidate modifiers | 7.26 | .431 | 6.65 |
| Hybrid | **6.56** | **.361** | **5.87** |

Against the closest CATE competitor the hybrid reduced error by **9.7%, 16.3% and 11.8%**, respectively. In 4,000 paired resamples of designs, the middle 95% of the reductions in outcome units were .46–.94, .050–.089 and .53–1.04. These ranges hold cancer, mechanism and effect-size strata fixed. All repeated observations of a design stayed together. They describe sensitivity to the simulated draws within those strata.

The hybrid also had the lowest overall ATE and pooled arm error in all six reader–outcome comparisons. An exception within assignment subgroups was randomized RMST, where the full hybrid's ATE error was 1.252 and the simple arm means gave 1.240. Calibration also deserves a separate comparison.

| Full hybrid, both draws | Control error | Treated error | Control / treated grouped calibration | Control / treated slope | Treatment-effect slope |
|---|---:|---:|---:|---:|---:|
| Binary | 9.92 | 10.01 | 2.87 / 2.88 | 1.02 / 1.02 | .89 |
| Continuous | .636 | .652 | .130 / .153 | 1.01 / 1.00 | .71 |
| RMST | 9.56 | 9.66 | 2.62 / 2.54 | 1.05 / 1.05 | .97 |

The slopes relate the true values to predictions after centering within study. A slope of one indicates the right scale in this pooled linear comparison. Both continuous arm slopes were close to one, yet the slope for their difference was only .71. Shared prognostic accuracy can hide errors in predicting benefit. Grouped calibration was better than for the sparse competitor in both arms for all outcomes. Simple arm averages sometimes had smaller calibration errors because a constant prediction requires calibration of only one mean.

## How much do the learned weights add?

On the primary draw, averaging the same 14 regressions equally gave CATE errors of 6.61, .360 and 5.92 with the full reader. Learned weighting gave 6.51, .362 and 5.84. The gap was larger for grouped arm calibration, where learned weighting reduced pooled error from 3.48 to 2.93, .196 to .147 and 3.23 to 2.51. For average RMST benefit, equal weighting did better, 2.25 versus 2.34. Much of the strong CATE performance appears to come from the component regressions and their combination. The comparison with ordinary regressions cannot assign all the gain to meta-learning.

A separate test of [weights that adapt to individual patients](pfn_patient_adjustment_2026-12-20.md) found only small changes on seven earlier collections. That model was outside the reserved comparison. An exploratory average with an interaction regression aligned to the hybrid’s arm means gave CATE errors of 6.49, .353 and 5.78 on the primary draw. Its grouped arm calibration worsened for all three outcomes. I would keep that comparison exploratory.

## Why individual benefit remains difficult

In the [repeated study](pfn_repeated_trials_2026-12-20.md), we compared predictions made from two independent draws of observations. Half the squared difference between predictions estimates the part of mean squared error that changes with assignment, observed response and censoring. The product of the two errors estimates the part that persists on average. We did this separately for study averages and for each patient's deviation from the study average.

| Outcome | ATE error with randomized / selective treatment | Variation recovered with randomized / selective treatment | Share of ATE squared error sensitive to the draw | Share of centered CATE squared error sensitive to the draw |
|---|---:|---:|---:|---:|
| Binary | 1.70 / 3.40 | 21.7% / 16.5% | 26.5% | 8.5% |
| Continuous | .047 / .208 | 44.9% / 4.7% | 11.3% | 8.0% |
| RMST | 1.25 / 3.05 | 30.6% / 22.3% | 29.1% | 8.7% |

The last two columns pool the policies. The estimates apply to the same charts, mechanisms, readers and context sizes. Taking new observations on the same histories would leave much of the prediction error in place. Persistent error could come from limited documentation, poor representations, shrinkage, inadequate adjustment, a fixed patient sample or several of these together.

The impairment with selective prescribing extended beyond a larger average error. For continuous outcomes it eliminated most of the recovered patient differences. Even on the zero-effect conditions the full hybrid predicted variation with root mean square .46 points for binary, .134 noise standard deviations for continuous and 1.70 percent of the horizon for RMST.

### Could calibration repair the three-way problem?

For the product of three features, the full hybrid recovered 2.4%, −24.1% and −8.7% of patient variation across the two draws. Supplying all 78 documented fields instead yielded 21.7%, 1.2% and 22.5%. This implicates the representation, though the continuous result remained poor even with direct access to the measurements.

In the primary draw the correlations of predicted and true patient differences for this product were .24, .06 and .004. Even fitting the best monotone transformation separately within each study **using the true effects after prediction** recovered just 15.8%, 2.7% and .4%. This diagnostic gives an optimistic estimate of what preserving each ranking could accomplish. For these studies a new calibration scale alone would leave much of the problem intact.

### Did a different survival adjustment help?

Changing the censoring weights on the second draw shifted RMST CATE error from 5.892 to 5.886 percent of the horizon and ATE error from 2.313 to 2.309. Under differential censoring CATE error moved from 5.645 to 5.635. Having adequate support in both arms does not ensure independent censoring given the observed chart. These differences provide little basis to change the default.

## What did we learn from other cohorts?

The [transfer comparison](pfn_transporting_curves_2026-12-20.md) used 22 synthetic cohorts from six cancer families. It tested the same fitted models on patients from a different cohort within each cancer. The cohorts had already been used in exploratory analyses. These tests show how the results depend on the outcome mechanism.

* **Dated trajectories.** In 1,116 conditions with equal weight given to each of the three mechanism families, adding level, change, curvature and variability to the combined reader reduced CATE error from 7.28 to 7.03, .370 to .317 and 6.83 to 6.46. RMST calibration in the treated arm moved slightly in the other direction, from 2.90 to 2.91.
* **Learning numbers without outcome supervision.** Across these conditions and 432 time-window conditions, a [reader trained to predict linked measurement summaries](pfn_pairing_transfer_2026-12-20.md) did best against its masked control for arm prediction. It won 59 of 72 comparisons by cancer, mechanism family and outcome, with 44 wins for CATE, 47 for ATE and 39 for pooled arm calibration. Both models also had the same text and trajectory features. With the time-window mechanisms, the additional numeric input changed binary arm error from 10.296 to 10.293. A win count alone can overstate practical gains. Against the reader trained with historical treatment questions, the paired reader won only five of 12 pooled comparisons for each of arm, CATE and ATE error. That comparison also changes the width and training budget.
* **Summarizing visits.** Replacing the four smooth summaries with [rank-based summaries](pfn_visit_transfer_2026-12-20.md) helped pooled arm error in 21 of 24 comparisons across the two input types, four mechanism families and three outcomes. CATE improved in 13 of 24. I would test this again before changing the reader.

## What changed in ovarian cancer?

Of 5,120 proposed ovarian histories, 4,898 had appeared in earlier exploratory analyses. The exclusion from the primary analysis preceded outcome generation. In the primary draw, variation recovered by the full hybrid in ovarian cancer was 17.3%, 12.6% and 11.7%. Pooling it with kidney cancer and melanoma gave 19.1%, 21.1% and 22.3%, compared with 20.0%, 25.2% and 27.4% in the two reserved populations. Differences between cancer populations deserve more weight than the large number of simulated conditions might suggest.

## Checking the results

The [evidence archive](pfn_reader_evidence_2026-12-20.zip) contains aggregate scores, study-level moments, protocols and checksums. It excludes individual histories and forecasts. In the spreadsheet, each `source_table` is relative to the archive and the `filters` column selects a single source row. A condition count can include both draws. Many conditions share the same patients.

| Question | Location in the archive |
|---|---|
| Primary reader comparison | `evaluation/summary/eligible` |
| Repeatability and prescribing | `evaluation/replicate/summary/eligible` |
| Alternative estimators using the same features | `reader_controls/summary` |
| Patient-specific weights | `person/fit` and `person/summary` |
| Transfer to other cohorts | `transport_paths/summary`, `numeric_transfer/summary` and `visit_shapes/summary` |

The scoring software checks both sets of predictions against the frozen protocols. The comparison with classical regressions initially expected only the main prediction for the second draw. The corrected scorer validates the three additional survival forecasts specified in that protocol and uses only the reference in the matched comparison. The fits and stored forecasts were unchanged.

From the research checkout, verify the archive with the following command. Verification reconstructs the primary summaries and repeated-study results from the stored moments.

```bash
python -m scripts.estimator_lab.reader_evidence verify docs/pfn_reader_evidence_2026-12-20.zip
```
