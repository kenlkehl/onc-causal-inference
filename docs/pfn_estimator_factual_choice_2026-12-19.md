# Learning which predictor to trust within a study

A [distributed linear predictor](pfn_estimator_kernel_2026-12-19.md) recovered some variation that the original model missed in binary studies. It also lost substantial information in some continuous studies. The next test asks whether the outcomes of ordinary study patients tell us which to use. It uses no other model of the treatment mechanism from the simulator.

## What can be scored

For binary and continuous outcomes let $e=E[A\mid X]$ and $m=E[Y\mid X]$. Suppose the usual conditions for identification hold. In a new patient with the same covariates, write $r=A-e$ and $u=Y-m$. The following identity holds for any fixed contrast prediction $d$.

$$
E[(u-rd)^2\mid X]= E[\operatorname{Var}(Y\mid X,A)\mid X]+e(1-e)(\tau-d)^2.
$$

To verify the identity, substitute $u=r\tau+\epsilon$ and use $E[\epsilon\mid X,A]=0$. In a comparison between two estimates, the first term cancels. This is the residual objective behind [Nie and Wager’s R-learner](https://arxiv.org/abs/1712.04912). It provides a way to assess a treatment difference even though each patient experienced just one treatment. The score puts most weight on the patients with assignment probabilities near one half. A patient with no chance of receiving one of the treatments contributes no information to this comparison. The identity neither establishes exchangeability nor tests for unmeasured confounding.

## The experiment

Divide the context patients into three folds balanced by assignment. Fit the original estimator and the alternative source mixture on the other two folds. That includes their supervised feature selection and internal nuisance estimation. Predict the two contrast functions for the unused patients. Estimate the assignment and outcome regressions on exactly the same training portion. Repeating yields two out-of-fold predictions and one pair of residuals for every patient. The pretreatment representation uses all context covariates, including the covariates of the unused fold. It sees no assignments or outcomes. New query patients have no role in these choices.

The goal is to change the prediction of **variation** while retaining the original mean level. In each fold project $u$ and the columns $r d_j$ off $r$. This removes a fold-specific constant treatment effect. Denote the resulting vectors by $v,x_0,x_1$. Define $q=x_1-x_0$ and $b=v-x_0$. With $d_0$ the original prediction, the empirical reduction in residual loss for moving a fraction $w$ towards $d_1$ is

$$
2w q^\top b-w^2 q^\top q.
$$

This is a measurement on held-out factual responses. The same responses select $w$, so their fitted score would be optimistic as a final performance estimate. Measure performance separately in the query patients.

The [model selection code](../scripts/estimator_lab/contrast_validation.py) includes three strategies.

* **Blend** uses candidate fractions 0, .125, .25, .5, .75, 1. Give keeping the current estimate half the prior probability and divide the other half equally. Weight the grid by the exponential of the loss reduction divided by $2T\hat\sigma^2$. The noise estimate is the larger of the mean of $b^2$ and its average weighted by $q^2$. Use the resulting mean fraction.
* **Scale** only changes the slope of the current predicted deviations.
* **Joint** lets the slopes on both $x_0$ and $x_1-x_0$ change, unconstrained in sign or sum. In both slope models give no change prior mass one half. Average over four Gaussian prior widths (.05, .10, .20, .40) on the change in units of residual SD. In standardizing each contrast direction, add a variance floor equal to the square of 1.5% of residual SD to avoid large multipliers for tiny differences. The largest of the direction-specific noise estimates and overall mean residual square is used as the common noise estimate.

The default temperature $T=2$ halves the estimated evidence. The comparison includes the untempered $T=1$ for blending and joint adjustment. This is a sensitivity analysis, not an inferential correction. Folds share training patients and residuals use estimated nuisance functions. These weights have no general calibration guarantee.

Finally, fit each predictor on the entire context. Apply the chosen weights to both models' deviations from their own context mean. Split the change equally between the two arms and clip to the outcome bounds. The resulting average can change after clipping or for a different mix of patients. The score does not directly target average effect error or arm calibration. Evaluate them explicitly.

The study uses the 37 cases in the [public development profile](pfn_estimator_other_suite_2026-12-19.md). It addresses binary and continuous outcomes. Censoring would introduce additional assumptions and potentially require refitting censoring weights within the same folds. There is no survival claim from this experiment.

## Results on the initial development studies

The bounded blend improved all four error measures for the binary studies in aggregate. It gave up a little accuracy for continuous outcomes. In comparison, the alternative alone or unrestricted recalibration could lose substantially more. The three history studies in each endpoint are subsets of the larger groups.

| Data | Predictor | Patient effect | Average effect | Arm | Calibration | Personalization |
|---|---|---:|---:|---:|---:|---:|
| 27 binary | Original | 8.09 | 3.68 | 7.07 | 3.58 | 40.8% |
| 27 binary | Blend | 7.86 | 3.65 | 7.00 | 3.57 | 44.7% |
| 27 binary | Joint | 8.01 | 3.66 | 7.05 | 3.57 | 42.0% |
| 3 binary with histories | Original | 14.40 | 6.23 | 9.05 | 5.08 | 9.7% |
| 3 binary with histories | Blend | 13.55 | 6.10 | 8.71 | 5.03 | 21.7% |
| 10 continuous | Original | .148 | .040 | .177 | .049 | 88.7% |
| 10 continuous | Blend | .151 | .040 | .178 | .048 | 88.3% |
| 10 continuous | Joint | .144 | .040 | .176 | .048 | 89.5% |
| 3 continuous with histories | Original | .131 | .043 | .251 | .049 | 93.6% |
| 3 continuous with histories | Blend | .136 | .043 | .252 | .048 | 93.0% |

Errors are root mean square errors in percentage points or context outcome standard deviations. The calibration column uses mean discrepancies within predicted groups in each arm. The blend gave the alternative a mean weight of .379 on the binary histories and .082 on the continuous histories. Applying the alternative exclusively had reduced continuous personalization on histories from 93.6% to 53.2%. The comparative loss identified much of this risk.

## Independent draws from the same public generator

Freeze the above procedure. Compare the default blend at $T=2$ with the original predictor. The main comparison includes all 37 specifications in their original proportions. Report binary and continuous outcomes separately and include a separate check on the histories. Patient effect, average effect, arm mean and arm calibration errors and personalization all matter. The two unconstrained slope methods, direct replacement and alternative temperatures are exploratory comparisons only.

Use twelve new draws of all 37 studies with no tuning between draws. The [replication evaluator](../scripts/estimator_lab/renew_studies.py) adds $527000000+1000000k$ to the original seed for repetition $k=0,\ldots,11$. This preserves any sharing between paired studies. It generates new patients and noise and also new law parameters where the author randomizes those. It preserves the original context and query sample sizes, outcome types, availability of each input and generator formulas. This is a check on the stability of an apparent improvement under sampling from a known design. It cannot demonstrate generalization to different mechanisms or real clinical records.

Estimate the paired changes on the same patients and resample complete repetitions with replacement 4,000 times. Recalculate root errors and ratios after aggregation in each draw. The 2.5th and 97.5th percentiles reflect Monte Carlo variability only. With twelve repetitions the limits are approximate. There are 444 simulated studies under this plan, including 72 with histories. No estimator is trained across these studies.

## What happened on the 444 new studies?

**The primary blend made little difference overall.** When the study included histories it could make some predictions worse. Retain the frozen estimator. These are findings about the estimator and historical chart processing in this public comparison. The newer text and numeric readers have a [separate evaluation](pfn_estimator_transport_2026-12-19.md).

Each entry gives the original estimate followed by the blend on identical patients. Errors are RMSE in percentage points of risk or units of the context outcome SD. Gain is the percent reduction in within-study treatment effect MSE relative to a constant effect.

| Outcome and inputs | Studies | CATE | ATE | Arm mean | Arm calibration | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Binary, all | 324 | 7.708 / 7.682 | 2.730 / 2.730 | 7.458 / 7.451 | 3.093 / 3.079 | 36.98 / 37.44 |
| Binary, with histories | 36 | 11.394 / 11.390 | 2.665 / 2.666 | 9.170 / 9.169 | 3.651 / 3.698 | 32.33 / 32.38 |
| Continuous, all | 120 | .159 / .159 | .051 / .051 | .152 / .152 | .050 / .050 | 86.83 / 86.82 |
| Continuous, with histories | 36 | .174 / .181 | .049 / .049 | .181 / .183 | .055 / .057 | 86.13 / 84.87 |

Across the twelve repetitions, the blend lowered overall binary CATE error in nine. Its aggregate change was −0.025 points with a paired resampling range of −0.078 to +0.036. The overall continuous change was less than .0001 SD with a range of −.0031 to +.0034. These are the 2.5th and 97.5th percentiles of 4,000 paired bootstrap draws of whole repetitions. They address only simulation variability for these 37 study designs, with just twelve independent repetitions. Error on either arm can move in a different direction from error in benefit.

In the smaller group with histories, binary arm calibration error went up in all twelve repetitions. The aggregate increase was .046 points. Continuous CATE error went up .0071 SD. Six designs contributed to this subset. This is a warning against choosing a method from the aggregate alone.

Taking only the alternative gave binary and continuous CATE errors of 8.61 points and .251 SD. Allowing unconstrained slopes gave .154 SD on continuous responses in the exploratory joint fit, with higher binary error of 7.78 points. These extra comparisons do not establish a general selection rule.

## Reproduction

Use the same frozen bundle and [factual input arrays](pfn_estimator_information_2026-12-19.md).

~~~bash
model=research_models/study_effects
frozen=$(sha256sum "$model/model.json" | cut -d' ' -f1)
python -m scripts.estimator_lab.contrast_checks 0 --bundle "$model" --frozen "$frozen"
python -m scripts.estimator_lab.contrast_checks --bundle "$model" --frozen "$frozen"
for part in 0 1; do
    python -m scripts.estimator_lab.renew_studies "$part" --bundle "$model" --frozen "$frozen"
done
python -m scripts.estimator_lab.renew_studies --bundle "$model" --frozen "$frozen"
~~~

The [tests](../tests/test_estimator_contrast_validation.py) check invariance to fold-specific treatment levels, scale invariance, a known change in which prediction is better, and independence from the other query patients.
