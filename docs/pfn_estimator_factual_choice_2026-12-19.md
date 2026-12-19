# Learning which predictor to trust within a study

A [distributed linear predictor](pfn_estimator_kernel_2026-12-19.md) recovered some variation that the original model missed in binary studies. It also lost substantial information in some continuous studies. The next test asks whether the outcomes of ordinary study patients tell us which to use. It uses no other model of the treatment mechanism from the simulator.

## What can be scored

For binary and continuous outcomes let $e=E[A\mid X]$ and $m=E[Y\mid X]$. Suppose the usual conditions for identification hold. In a new patient with the same covariates, write $r=A-e$ and $u=Y-m$. The following identity holds for any fixed contrast prediction $d$.

$$
E[(u-rd)^2\mid X]= E[\operatorname{Var}(Y\mid X,A)\mid X]+e(1-e)(\tau-d)^2.
$$

To verify the identity, substitute $u=r\tau+\epsilon$ and use $E[\epsilon\mid X,A]=0$. In a comparison between two estimates, the first term cancels. This provides a way to assess a treatment difference even though each patient experienced just one treatment. The score puts most weight on the patients with assignment probabilities near one half. A patient with no chance of receiving one of the treatments contributes no information to this comparison. The identity neither establishes exchangeability nor tests for unmeasured confounding.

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

## Reproduction

Use the same frozen bundle and [factual input arrays](pfn_estimator_information_2026-12-19.md).

~~~bash
model=research_models/study_effects
frozen=$(sha256sum "$model/model.json" | cut -d' ' -f1)
python -m scripts.estimator_lab.contrast_checks 0 --bundle "$model" --frozen "$frozen"
python -m scripts.estimator_lab.contrast_checks --bundle "$model" --frozen "$frozen"
~~~

The [tests](../tests/test_estimator_contrast_validation.py) check invariance to fold-specific treatment levels, scale invariance, a known change in which prediction is better, and independence from the other query patients.
