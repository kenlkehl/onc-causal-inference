# What would change if the same patients took part in a second trial?

December 20, 2026 · Independent repetition of factual treatment studies

Suppose the true individual benefits vary a great deal, but the model predicts an effect close to the average for almost everyone. There are at least two explanations. The observed outcomes may be too noisy to learn much reliably in a study of this size. Or the estimator might repeatedly miss the same patterns. Which explanation is more important can differ for the average effect, the differences between patients and the individual arm outcomes.

## Design

Use the [reserved study](pfn_reserved_histories_2026-12-19.md), including its 4,096 context and 1,024 new patients per population. Keep the same patients, charts, estimated representation, response mechanism, follow-up horizon, assignment probabilities, noise distribution and censoring law. Draw a **second independent set of treatments, outcomes and censoring times** for the context patients. Estimate effects twice with the same frozen model. Each fit sees exactly one factual observation per patient and no knowledge of the other fit. Randomized and observational assignments remain paired within each repetition. Keep the primary comparison of readers on its original sample.

The [second draw](../scripts/estimator_lab/replicate_draw.py) uses the primary simulator's parameter draws, including distributional parameters that were originally interleaved with the patient observations. It reproduces every original observed time, event and outcome before drawing new observations with its own random stream. Both estimates must have empirical support through the restriction time for a paired RMST comparison. The paired target is conditional on meeting that support criterion. This keeps the two estimates independent within a fixed supported design when each draw has its own support check.

Use the original large text reader, the historical text and series combination, the two primary reader choices and the model using all available structured features. Identical entries count once. Also use the arm means to provide a reference for average-effect noise. The [evaluation code](../scripts/estimator_lab/reader_replication.py) keeps the repeat predictions in a separate directory. The main forecasts need only be available at scoring time.

The main repetition analysis uses the [two populations with fresh evaluation patients](pfn_reserved_histories_2026-12-19.md#patients-and-independence), kidney cancer and melanoma. Tables under `replicate/summary/eligible` cover these patients. The parent directory retains results for all three populations, including the earlier ovarian histories.

## What we can estimate

Consider a scalar patient prediction $F$ and the true conditional mean $t$. For this simulation, condition on the full context and target covariates, the treatment mechanism, the response distributions, and the frozen readers and model. Write $F_1$ and $F_2$ for independent estimates made in the two studies. Independence and identical distributions give

$$
\begin{aligned}
E[(F_1-F_2)^2/2]&=\operatorname{Var}(F),\\
E[(F_1-t)(F_2-t)]&=(E[F]-t)^2.
\end{aligned}
$$

The left sides add to the expected mean squared error. In the observed pair their two sample counterparts add exactly to the average squared error in the two runs. The first measures the part sensitive to changes in the factual data. The second measures the part that persists on average. The estimate of this second quantity **can be negative** because it is a product of two errors. Report all estimates, including negative values. Average over patients within study and then weight each included study equally.

Compute this decomposition separately for the control arm, treated arm and individual effect. Apply the same identities to each study's mean prediction and separately to deviations around that mean. The latter decomposition measures sources of error in personalizing predictions even with the average removed. Differences in treatment assignment are one source of the variable part. The persistent part can reflect lost measurements, confounding, regularization, missed interaction terms, the particular patient sample, censoring bias and other effects. The study cannot assign it uniquely to any of these causes.

For the centered predictions also report three ratios, each based on pooled within-study moments. Write $D$ for centered true effects, $P$ and $Q$ for the two centered estimates and $M=(P+Q)/2$.

* $E[MD]/E[D^2]$ measures how strongly the estimates respond to real variation. It can be small even when every prediction has the right sign.
* $E[MD]/E[(P^2+Q^2)/2]$ is the slope used to calibrate a forecast. A value near one can coexist with severe loss of real variation.
* $E[PQ]/E[(P^2+Q^2)/2]$ estimates how much predicted variation repeats. Perfectly repeatable estimates can still be wrong.

We also express persistent error relative to always predicting the true average. This is the implied gain if we could average predictions from an unlimited number of independent factual repetitions **on these same patients**. That thought experiment requires new outcomes. Resampling a single observed study, refitting on new random seeds or using a larger model would not in general give the same gain.

## Secondary survival comparison

On the second draw only, use the chosen combined representation on all supported survival conditions and examine the [follow-up calibration](pfn_followup_weighting_2026-12-19.md) alternatives. The main comparison here is with censoring calibrated separately by arm and a maximum weight of 20. Report the limits of five, both alone and with a mean correction, as secondary. Check arm predictions, calibration, average benefit, patient benefit and spurious variation under the two censoring mechanisms. The endpoint remains RMST.

## Running the comparison

Use the model plan, experiment directory and digest generated by the primary protocol, with forecast retention and all secondary weighting comparisons enabled. Freeze this companion plan before the first simulated observations. The second draw can run on independent shards alongside the primary, with one process per shard. The experimental change to the follow-up model runs only in its own process. After all primary and secondary predictions are complete, create the paired report. The [software tests](../tests/test_reader_replication.py) cover all response types, reconstruction of the parameters and factual observations, repeated outcomes, known moment identities, the ordering of the runs, RMST alternatives and detection of damaged output.

~~~bash
out=lab/reader_work/evaluation
runner=(python -m scripts.estimator_lab.reader_replication "$out/plan.json" "$out" --frozen "$digest")
repeat=$("${runner[@]}")
"${runner[@]}" --replication "$repeat"
"${runner[@]}" --replication "$repeat" --report
~~~
