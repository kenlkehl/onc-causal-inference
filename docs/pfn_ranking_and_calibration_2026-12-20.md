# Would calibration alone fix the individual treatment predictions?

December 20, 2026 · Exploratory analysis of frozen synthetic forecasts

A doctor could be interested in at least two questions. Which people stand to gain the most? How large is the benefit for one of those people? Small errors in order can have little practical importance if two patients have very similar expected benefits. On the other hand a model could rank all of the patients correctly and still be wrong by a factor of ten about how much they would gain.

This analysis uses forecasts from the [first reserved study](pfn_reserved_histories_2026-12-19.md). The model choices and the primary endpoints were already frozen. This secondary analysis was proposed while that study was running, before reading its aggregate results. The scorer sees the simulated conditional means and the already saved predictions. No patient-level recalibration, selection of a model or feedback to training takes place here.

## How to tell ranking from calibration

The individual contrast $d_i$ is the difference between the patient's expected outcomes under arms one and zero. Write $f_i$ for the forecast. For a constant predictor everyone has the same rank. Use all unordered pairs of people in the same study and calculate

$$
R=\frac{\sum_{i<j}(d_i-d_j)\,\mathrm{sign}(f_i-f_j)}{\sum_{i<j}|d_i-d_j|}.
$$

A perfect ranking gets 100%, random ordering has mean zero, a complete reversal gets −100% and ties get zero credit. The weight for each pair is the magnitude of the difference in actual benefit. To see why this matters, a ten-point error in who benefits more carries ten times the weight of a one-point error. Combine numerators and denominators across studies after dividing each by the squared number of prediction patients. A study with no real variation contributes zero to both. No pair spans studies. This measure describes the order of conditional means in synthetic data. It cannot identify a particular person's two potential outcomes from one observation.

There is also an allocation interpretation. Imagine offering treatment one to the top fraction $q$ of patients ordered by predicted benefit. Compare their expected benefit with offering the same treatment at random to fraction $q$. For anyone tied at the cutoff use the same probability, chosen to respect the quota exactly. Scale the gain by the entire number of patients, including those outside the treated group. Twice the area under the curve of this gain from $q=0$ to $1$ is the numerator of $R$ divided by $n^2$. To verify this, a person with midrank $r$ starting at zero from the bottom has integrated selection probability $(r+1/2)/n$. Subtract $1/2$ for random selection and then sum over people. The same identity for a perfect ranking gives the denominator. We also compare the best fifth and best half using both signs for which outcome is favorable. These are hypothetical allocation exercises, with no claims about clinical use.

## Three limits to what recalibration can do

Remove the means of $f$ and $d$ separately in each study. Let $V$ be the average centered true variance, $P$ the predicted variance and $C$ the covariance. Then the fraction of variation recovered in squared error is

$$
G=\frac{2C-P}{V}=\rho^2-\left(\sqrt{P/V}-\rho\right)^2,
\qquad \rho=\frac C{\sqrt{PV}} .
$$

The second expression requires positive variances. This identity is useful because increasing the spread to match the true spread can make error **worse**. If $\rho=.4$ and the estimates have a spread of .4 times the true standard deviation, multiplying all centered estimates by 2.5 will move the gain from 16% to −20%. Imperfect predictions should generally vary less than the underlying truth. A model that is correct on average at every prediction level has $C=P$.

To ask how much disagreement could disappear without changing the ordering, calculate three increasingly optimistic upper bounds. All three preserve the forecast mean in every study.

* **One common scale** can at most capture $\max(0,C)^2/(P V)$ of the variation. This uses the best nonnegative multiplier for all centered estimates of one endpoint.
* **Separate scales** take $\max(0,C_s)^2/P_s$ separately for each study, then average these explained variances and divide by $V$. A study with a constant prediction has no scale to adjust and contributes zero explained variance.
* **Any monotone relationship** may merge neighboring ranks and stretch some gaps more than others. It cannot reverse ranks or separate tied forecasts. The best possible value in one study is the variance of the isotonic projection of the centered truth onto the ordering of the scores. The projection is constant at the truth's mean in each pooled group, so its variance is exactly the reduction in squared error. Average those variances and divide by $V$.

The last calculation grants an exceptional advantage, knowledge of the simulated truth for every new patient and a separate nonlinear transformation in every study. It is an in-sample ceiling on these exact patients. A gap below 100% even there cannot be closed by recalibrating alone. The [score implementation](../scripts/estimator_lab/ordering_metrics.py) returns only aggregate moments. [Tests](../tests/test_ordering_metrics.py) compare the rank calculation with an explicit pair sum and integration over allocations, and check ties, rescaling and known isotonic solutions.

## Expected value at a zero threshold

For this exercise treat a higher outcome as desirable and consider the choice of arm one favorable when the forecast is positive. Ties split evenly. The exercise uses only the outcome, with no time discount, treatment harm or cost. The same gain relative to the best uniform arm results if the outcome's sign is reversed and the preferred arm is reversed as well.

For a set of forecast choices $a_i$ let

$$
L=\frac1n\sum_i a_i d_i-\max(0,\bar d),
\qquad
L_* = \frac1n\sum_i\max(0,d_i)-\max(0,\bar d).
$$

$L$ is the expected gain over knowing the better uniform arm for this study. The maximum $L_*$ requires perfect knowledge of who benefits. If everyone should receive the same arm this maximum is zero. Making mistakes can give a negative gain, including on those studies. Report the average gain and regret $L_*-L$ across all supported studies. Contrast this with choosing one treatment for the entire group from the **forecast** mean. The difference separates the advantage of personalization from error in predicting the study average.

Use the same diagnostics for the two arm means where applicable, keeping the zero-threshold exercise specific to the effect. Compare the primary text and combined candidates and their corresponding controls, arm means, and the complete shuffled table. Summarize by population, assignment mechanism, source of treatment variation and effect scale, and keep separate tables covering the earlier ovarian records. The same patients participate in multiple studies. Neither those studies nor the pair comparisons are independent clinical replications.

## Reproduction

After completing the primary and secondary reports, run the [independent scorer](../scripts/estimator_lab/reader_order.py). It checks that the fixed studies and saved predictions have the expected hashes. It also reproduces the patient errors in both arms, treatment effects and average effects before summarizing the ordering statistics. The common scaling and regret at zero are cross-checks of earlier diagnostics. The additional calculations include the value of ordering with ties, per-study linear and nonlinear bounds, and the comparison with choosing based on the model's predicted average.

~~~bash
python -m scripts.estimator_lab.reader_order lab/reader_work/evaluation \
    --frozen 08241537aa7c1a97563df6bc1ef7f8987b0379f98fc5346f6be283553595730a
~~~

Use `summary/eligible/order` for the primary population and `summary/order` for the analysis including ovarian patients. The table identifiers `c`, `t` and `d` represent arm zero, arm one and their difference respectively. In the order tables `pairs`, `fifth` and `half` are percentages of the maximum ranking gains. The columns ending in `_gain` use the endpoint scale. The first is twice the area under the allocation gain curve. The other two give the average gain in the two directions of preference. A blank ratio means there was no variation, forecast difference or opportunity needed for the ratio to be meaningful.
