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
