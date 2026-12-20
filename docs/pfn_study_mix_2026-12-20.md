# How much does the answer depend on the mix of treatment studies?

December 20, 2026 · Sensitivity analysis specified before examining the reserved forecasts

The main question is whether adding a way of reading the numbers in a note helps on new patients. A simulation average can be misleading if it gives a particular question more weight than that question would have in practice. For example, what if a larger fraction of future studies have little meaningful variation in treatment benefit?

This analysis uses the [ten mechanism families](pfn_reserved_histories_2026-12-19.md) in the reserved kidney and melanoma populations and two independent sets of [factual observations](pfn_repeated_trials_2026-12-20.md) of those same people. It changes no forecasts or model choices. It is a secondary sensitivity analysis. **It cannot say what happens with a mechanism missing from the study.**

## Which comparisons matter?

Compare adding the full numeric PFN branch to the note model, with and without a separate series of dated measurements. Also compare adding the separate series to the text model that already uses the numeric PFN. Repeat against the reference with access to all 78 original documented fields. The last comparison measures the distance to one alternative given better information. That alternative is itself estimated with error.

For each outcome, use the same set of conditions with adequate follow-up in both repetitions. The starting mixture counts each supported condition equally. Within each mechanism family leave the relative frequencies of people, assignment rules, effect magnitudes and populations unchanged. Vary only the overall share of the ten families. Compute the results on the combined assignment rules and on each separately.

For every family $k$ calculate

$$
d_k=E[\text{squared error of baseline}-\text{squared error of candidate}\mid k].
$$

Positive values favor the candidate. The first comparison is CATE. Also evaluate error in the mean effect, error in variation around the mean and error of each arm forecast. Each is a separate question. A mixture designed to make CATE difficult need not be the one that makes risk prediction difficult.

## How far can the mix change?

Let $p_k$ be the starting shares. With at most $\epsilon$ of the studies reassigned to other families, the least favorable improvement is

$$
\min_q\ \sum_k q_k d_k,\quad q_k\ge0,\quad \sum_k q_k=1,\quad
\frac12\sum_k|q_k-p_k|\le\epsilon.
$$

One can solve this exactly by moving mass from the largest $d_k$ to the smallest, then from the second largest and so on. To see why, if two donors give up mass at different rates of improvement, replacing the less favorable donor with an available donor of larger $d_k$ can only reduce the objective. The reverse argument always favors the smallest $d_k$ as recipient. Each transfer is linear until a donor runs out. Invert these segments to find the smallest change that eliminates the improvement. A tie already at the starting mix requires zero change. An improvement in every family cannot be reversed within these mixtures.

Report 10% and 25% transfers alongside the original mix. The weights minimize the difference in **squared** loss. The sign carries over to root mean square errors, whose difference is easier to interpret. The exact size of the resulting RMSE difference need not be the worst possible on that other scale.

## Is the disadvantage repeatable?

Searching over mixtures can produce a spurious disadvantage by emphasizing a noisy measurement. Fix the mixture that is most unfavorable on the first set of observations. Evaluate that same mixture on a second draw of treatment assignments and factual outcomes, with the same patients and true conditional means. Repeat in reverse. This tests sensitivity to estimation noise conditional on these patients and mechanisms. The two arms of each simulated trial have one observed response per person. No model ever sees both responses in a study.

The effects of changing the mix are descriptive. Four mechanism draws in each of two cancer populations give limited information about the range of biologically plausible mechanisms. No threshold here is a confidence bound. A continuous change in mixture proportions is an way to interpret the experiment. The prevalence of the mechanisms outside it remains unknown.

## Reproduction

The [sensitivity script](../scripts/estimator_lab/study_mix.py) works from the aggregate study tables in the [evidence package](pfn_reader_evidence_2026-12-20.zip). It also works on the local results after both studies have finished. It uses the recorded average of the two losses and the first loss to recover the second and checks the pairing, input support and error decomposition.

~~~bash
python -m scripts.estimator_lab.study_mix extracted_results analysis
~~~

The [tests](../tests/test_study_mix.py) compare the calculation with a linear program over arbitrary nonnegative weights, including ties and partial shifts.
