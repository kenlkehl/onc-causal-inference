# What can a number in a hidden visit teach the PFN?

December 20, 2026 · Self-supervised pretraining on synthetic notes

A reader can learn from the patient's own record. Suppose a note contains a series of numbers, with ambiguous abbreviations and no corresponding structured observation supplied. Withhold a few dates in that history. Ask the reader to predict the **measurements recorded on the withheld dates** using all the other dates. It gets repeated opportunities to learn which clues travel together without receiving any task-specific measurement label, treatment assignment or outcome. The supervised treatment estimator remains exactly the same.

This is a test of historical pretraining. At prediction time the reader receives the available chart up to treatment and uses every retained date. Nothing that happens after the index treatment is in either the reader's inputs or these training targets. A record elsewhere in the same chart can repeat an earlier result. Good performance at chart completion need not mean the model has learned a biological trajectory. The final assessment therefore measures how much these representations contribute to separate treatment studies.

## Where the labels come from

The [unsupervised dictionary](pfn_unseen_trajectories_2026-12-19.md) already assigns anonymous types to numeric mentions. The assignment comes from the masked surrounding text and the model's predicted distribution over possible numbers. No human supplies a list of laboratory tests, units, medical concepts or phrases to look for. The frozen language model was pretrained separately. Each anonymous type may still mix quantities or separate equivalent expressions.

Select the 64 types with the most historical training patients having results on two or more distinct dates. Exclude types whose 256 quantiles are all identical. Within a type, convert each amount into a score using the empirical fraction of historical training observations below it, counting ties halfway. Use the 256 equally spaced quantile midpoints as an approximation. A percentile $p$ gives the value $\sqrt{3}(2p-1)$. This transformation gives continuous uniform percentiles mean zero and unit variance, and limits the influence of extreme values and scale differences. Average the scores within each date and type. An unrecorded amount has no numerical target.

Randomly hide about 30% of each person's dates each epoch, subject to at least one visible date and at least one hidden date. Remove every note on the hidden dates together with all their prose, embeddings and number mentions. Rebuild the time gaps from the dates that remain visible. The masked-day design uses both earlier and later visits within the pretreatment period. It measures chart completion, a different task from forecasting the next visit. [Tests](../tests/test_hidden_dates.py) replace every withheld input with missing data and verify that the input batch remains identical.

## Why this can identify useful information

Consider a single recorded type. At a hidden measurement's date $t\le0$ in days relative to treatment, let $z(t)=2\cdot 2^{t/120}-1$. From the *visible* history $H$ predict an intercept $a(H)$ and a trend $b(H)$. Predict the hidden score using $a(H)+b(H)z(t)$. The hidden date is used when evaluating predictions. There is no input for a future treatment study's events or treatment labels.

A useful property of the squared-error objective is that the best population prediction is a conditional projection of the unobserved time course. Let $v=(1,z(t))^\top$, let $R$ be the numerical score, and let $w$ include the observation indicator and the within-person normalization in the loss. The minimizer solves

$$
E[w v v^\top\mid H]\begin{pmatrix}a\\ b\end{pmatrix}=E[w v R\mid H].
$$

When two kinds of visit times carry independent information, a good prediction can require preserving both quantities. A concentration of observations around one date leaves the trend poorly determined. Informative visits change the projection too. The fitted trajectory targets what would be **documented** on hidden dates. We cannot assume it represents an underlying health trajectory when the decision to record a value depends on symptoms.

There is also a third output per type, a logit for the probability that a hidden date includes that type. For each person average squared errors over recorded day and type combinations. Average the resulting losses over people with a recorded target. Add 0.20 times the binomial log loss averaged over all types, dates within patient and then patients. Training uses one random date split per person per epoch. The epoch selection patients keep the same split. Retain the model with the lowest combined loss, including epoch zero.

## Comparisons

Reuse every fourth 64-patient block from each of 21 historical cohorts. The historical patients assigned to the reference partition for other tasks are excluded from date training and validation. Also exclude histories with fewer than two dates and any that reached the chunk retention limit and dropped material. The latter exclusion prevents a hidden date from reducing the number of chunks visible on other dates.

Compare two readers with the same initial state, the same batches and the same split of each record. They share the [clinical PFN architecture](pfn_numeric_scale_2026-12-19.md), which includes within-note attention followed by a temporal transformer. One receives the scalar values on visible dates. The other receives zeros in that input while retaining the prose and the occurrence and context of each number. The reported validation controls include one that rotates whole predictions by one row in each batch, one that always predicts score zero and a separate ridge regression on the visible dates for each person and type. The ridge estimates use an intercept, the same time coordinate and a penalty of two on the squared norm of the coefficient pair. The masked and unmasked networks can use other measurements to make a prediction. The separate ridge uses only prior observations of that type within the visible history, with no sharing across people or types.

On each of the six development cancers, add the 128 predicted level and trend coefficients to the same 64 [local text features](pfn_unlabeled_words_2026-12-19.md). Compare both models' hidden layers and the 128 coefficients from the separate ridge as well. Add the two networks' predicted level and trend coefficients to a stronger [locally learned vocabulary](pfn_context_language_2026-12-20.md) and to the reader trained on historical studies. The 64 recording logits are auxiliary training outputs. No type is chosen using a clinical target. All the comparisons use a treatment estimator already trained on separate factual treatment studies. It always receives one assignment and one observed response for each context patient.

The main question is whether exposing the exact scalar improves on hiding it in the comparison using just local text features. We also compare the two to the separate trends, which already have access to the scalar values. All results on the six cancers are exploratory. This is the same population as in the other development studies.

## Running the experiment

Start with the previously trained [amount dictionary](pfn_unseen_trajectories_2026-12-19.md) and an uncompressed PFN cache. The [training and export](../scripts/estimator_lab/learn_dates.py) checks historical patients and archive metadata before preparing any response.

~~~bash
w=lab/reader_work
d=$w/hidden_dates
base=(python -u -m scripts.estimator_lab.learn_dates "$d" --cache "$cache" --bf16)
"${base[@]}" prepare
for k in pfn masked; do "${base[@]}" train --kind "$k"; done
"${base[@]}" export
fit=(python -u -m scripts.estimator_lab.reader_panel "$d/development")
inputs=(--paths "$d/values/develop" "$w/foreground/develop" "$w/language/graph/develop" "$w/anonymous/values/develop" "$w/recorded/develop")
direct=view_unlabeled_phrase+view_clock+view_graph_grouped
forms=(--views view_day_{pfn,masked,pfn_hidden,masked_hidden,separate}+view_unlabeled_phrase
       "$direct" "$direct"+view_day_{pfn,masked}
       view_large+view_day_{pfn,masked})
"${fit[@]}" {0..5} "${inputs[@]}" "${forms[@]}"
"${fit[@]}" {0..5} "${forms[@]}" --report "$d/summary"
~~~

## Can these features help predict differences that depend on the course over time?

The [temporal experiment](pfn_unseen_trajectories_2026-12-19.md) defines treatment studies from the raw course of changing measurements. The readers only see the notes. We repeat its 252 conditions and preserve the original treatment model, the observed responses and the 144 features of the historical text reader. We add each new set of numeric features in turn.

* The two hidden-date readers and separate trends use 128 features.
* The [paired-record readers](pfn_cross_record_learning_2026-12-19.md) provide 128 predictions of summaries of actual recorded histories. They were trained on about four times as many historical patients.
* The [trial readers](pfn_numeric_scale_2026-12-19.md) used the larger population and provide 80 coordinates each.

Within each of the three learning tasks we can compare giving the neural network the actual numerical amounts against hiding them. The direct comparison between different learning tasks also changes sample size, targets or feature width. The common 144 features include a separate reader trained with historical outcomes. This comparison measures the value of **adding** a different way to read the numbers.

Use the development study conditions without any selection based on measurement accuracy, including changes over time, interactions and common effects. Verify patient ordering and the identity of each simulated study against the original run. The [paired comparison](../scripts/estimator_lab/temporal_sources.py) builds the tables on the common supported observations. The diagnostic of individual measurement recovery is separate from treatment fitting.

~~~bash
dest=lab/reader_work/temporal_sources
run=(python -m scripts.estimator_lab.temporal_device "$dest")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report
~~~

The [numerical driver](../scripts/estimator_lab/temporal_device.py) holds the patient and reader selection fixed. It uses the [tensor implementation of the arm fits](pfn_arm_solver_2026-12-20.md) and requires an original CPU comparison for each of the seven representations. Controls cover all three outcomes and both assignment rules on the first trajectory question. The report requires agreement of every error and calibration statistic within 0.0000001.

## Do hidden visits teach the reader useful features?

**Yes, with a useful simpler comparison.** Within the PFN architecture, supplying the scalar values on visible dates reduced patient-effect error in 17 of 18 cancer and outcome combinations. It reduced arm error in all 18, ATE error in 13 and grouped calibration error in 14. The model trained to complete missing dates generally trailed a separate regression that estimated each patient's level and trend for one type of measurement at a time. Learning from additional patients was more useful for predicting a missing value than for preserving every difference that mattered for treatment response.

These are errors on 84 simulated studies per outcome in the six development populations. All entries include the same text representation, with the indicated features added. Each cell gives root mean squared errors for **individual effect / average effect / outcomes pooled over both arms**. Units are percentage points for binary outcomes, noise standard deviations for continuous outcomes and percent of follow-up for RMST.

| Additional features | Binary | Continuous | RMST |
|---|---|---|---|
| Predict hidden dates, amounts masked | 7.36 / 2.91 / 10.58 | .444 / .218 / .887 | 7.19 / 3.02 / 10.58 |
| Predict hidden dates, amounts supplied | 6.96 / 2.75 / 9.73 | .413 / .178 / .797 | 6.66 / 2.33 / 9.66 |
| Separate regressions on the same anonymous types | 6.94 / 2.63 / 9.49 | .399 / .137 / .754 | 6.57 / 2.07 / 9.30 |
| Predict paired measurements, amounts masked | 7.36 / 2.93 / 10.48 | .439 / .208 / .877 | 7.19 / 3.03 / 10.47 |
| Predict paired measurements, amounts supplied | 6.98 / 2.25 / 9.51 | .387 / .124 / .754 | 6.46 / 2.08 / 9.31 |
| Predict historical trial outcomes, amounts masked | 7.33 / 2.94 / 10.57 | .443 / .217 / .885 | 7.20 / 3.04 / 10.58 |
| Predict historical trial outcomes, amounts supplied | 7.19 / 2.98 / 10.46 | .440 / .219 / .874 | 7.10 / 3.00 / 10.49 |
| Infer each measurement type and fit population curves | 6.42 / 2.30 / 8.82 | .339 / .109 / .648 | 5.89 / 1.90 / 8.40 |

The additional features trained with paired measurements benefited from the numeric input in 17 of 18 comparisons of patient-effect error and 16 of 18 comparisons of average effects. The features trained on historical treatment outcomes benefited in 14 and 12 respectively. The seven solver checks had a maximum discrepancy below $4.1\times10^{-14}$.

A separate check helps explain the ordering. Supply direct labels for a diagnostic regression on recent measurements and changes during development. With the amount supplied, the hidden-date features and shared text captured 68.4% and 31.5% of the variation in those quantities. Hiding the amount reduced these percentages to 45.6% and 11.1%. The separate regressions gave 73.7% and 39.7%. None of the three recovered even 5% of variation in **curvature**. The population curve representation recovered 32.2%. These labels are available to the diagnostic alone.

The value of a reader depends on which aspect of the history is relevant. A useful predictor of a typical value can smooth away an unusual change in direction. For applications that need both, these results support keeping access to the dated measurements alongside features learned by completing masked visits.

## Does the training objective choose the best reader for treatment studies?

**The answer depended on what mattered to treatment.** On the 2,125 participants used to choose the epoch, the mean squared numerical score error on the hidden dates was .372 with the amount, .678 with the amount masked and .398 from the separate regression. Both neural fits selected epoch 24, the last epoch tested. Predicting zero gave .839. Shuffling the predictions from the model with amounts gave 1.303. This is an assessment on the epoch selection sample. It is sensitive to which values the documentation process chose to repeat.

For the separate five-mechanism development study, there are 30 conditions for each outcome, six cancers times five mechanisms. The left part of each entry is individual-effect RMSE, the middle number is average-effect RMSE and the right number is arm RMSE. Units are the same as in the history-dependent experiment above.

| Shared input | Added hidden-date features | Binary | Continuous | RMST |
|---|---|---|---|---|
| Local phrases | Model with amounts masked | 8.05 / 2.45 / 16.09 | .298 / .097 / .779 | 9.79 / 2.46 / 14.46 |
| | Model with amounts | 8.09 / 2.49 / 15.37 | .291 / .092 / .730 | 9.63 / 2.36 / 13.81 |
| | Separate regressions | 7.87 / 2.48 / 15.51 | .286 / .093 / .728 | 9.47 / 2.41 / 13.89 |
| Local phrases, timing and co-occurrence | None | 8.10 / 2.56 / 16.44 | .300 / .097 / .778 | 9.98 / 2.60 / 14.72 |
| | Model with amounts | 8.03 / 2.30 / 15.08 | .290 / .083 / .707 | 9.57 / 2.27 / 13.51 |
| Historical treatment studies and local phrases | Model with amounts masked | 7.10 / 2.01 / 10.27 | .229 / .063 / .461 | 7.63 / 1.66 / 9.12 |
| | Model with amounts | 7.03 / 2.03 / 10.23 | .229 / .063 / .459 | 7.60 / 1.67 / 9.04 |

With just the local phrases, supplying amounts helped the neural reader's arm prediction in 18 of 18 comparisons by cancer and outcome. It helped individual-effect prediction in 10 and grouped arm calibration in nine. The separate regressions beat the neural reader with amounts on individual effects in 16 of 18. Where kidney function and performance jointly modified benefit, the separate regressions reduced the centered error in treatment effects by 16%, 32% and 35% relative to predicting constant benefit. The model with amounts recovered 1%, 19% and 28%. Neither recovered even 1% on the interaction with a third factor. Using the neural model's hidden layer in place of its predicted coefficients also worsened individual-effect error in 16 of 18.

This suggests an important check when training on the patient's own history. A reader can improve on completion of the record by learning the common part of a test result. Identifying who responds to a treatment can depend on the remaining deviations. I would retain the separate fits as a comparison whenever testing a more elaborate temporal model.
