# Can the study tell us how much variation in patient benefit to predict?

December 19, 2026 · Exploratory study of calibration with randomized historical observations

A model can assign patients the right ordering but spread its forecasts too far apart or too little. Even a useful rank order can give worse numerical predictions than a common study effect if the spread is exaggerated. We want to know whether this can be diagnosed and corrected using information available **before observing new patients' responses**.

## An identifiable quantity

For a fixed study, let $p$ be the patient's predicted treatment benefit and $d$ its true conditional mean. Use $V$ for the variance of $p$ across patients and $C$ for its covariance with $d$. Centering both series removes the estimation error in the study average. Multiplying the deviations of $p$ by $a$ reduces the squared error versus giving everyone the same predicted difference by

$$
2 a C - a^2 V.
$$

This calculation gives three checks.

* Perfect calibration in the mean given the forecast implies $C=V$. Its converse need not hold.
* With $a=1$, the model improves on a common effect if $C>V/2$. Holding the order fixed, the best scalar multiple under squared error is $C/V$ for $V>0$ and $C>0$.
* The arm midpoint has the same decomposition. If $m$ is the midpoint and $d$ the contrast, the mean of the two arm squared errors is the squared error of $m$ plus one quarter of that of $d$. Calibrating both addresses risk prediction as well as treatment effects.

In a historical study we have a separate randomized sample with a single factual outcome per patient. Let $Z$ be the unbiased contrast signal formed from the [random assignments and observed responses](pfn_estimator_training_2026-12-18.md). Conditional on the context and the new patients' covariates, $\operatorname{Cov}(p,Z)$ is unbiased for $C$ when $p$ is fixed before those observations. We center using means over that same finite sample and divide by its size. This identifies the **difference** in expected squared errors. It does not tell us the variance of all true treatment effects or give a confidence interval for an individual.

## Fitting a correction with no study formula

The base model combines 14 treatment estimators. Use the same 22,519 supported historical studies, including studies with very limited treatment overlap. Split the studies into four random folds. Refit the nine networks that combine predictions for each fold using only the other three folds, with a separate subset of those for early stopping. This gives a [forecast for each historical study](../scripts/estimator_lab/held_studies.py) made without using its randomized follow-up in that fit. Retain the existing rule damping variation under weak evidence. Its settings had been chosen in development of the base model, so training results remain internal diagnostics.

Learn a correction to 1 separately by outcome and for each of the two targets. Write $a=1+b^\top\beta$. The variables in $b$ are fixed transformations of context diagnostics and model weights. These include the effective number treated, the number of columns, how much of treatment and response the nuisance models explain, and the apparent size of the variation among the fitted components. No predictor uses the composition of the new patient batch.

For each study divide the calibration loss by a context estimate of squared spread plus $0.04^2$ in training units. This keeps large deviations in a few high-signal studies from dominating. With $s$ this denominator, $r$ the number of historical studies for this endpoint and a prespecified penalty $\lambda=.1$, the estimate solves

$$
\left[\sum_i V_i b_i b_i^\top / s_i + r\lambda I\right] \beta
= \sum_i (\widehat C_i - V_i)b_i / s_i .
$$

The penalty pulls predictions towards their original scale. At application limit the multiplier to the interval from zero to two. Apply it about the mean predicted on the fixed sample of context patients used by the original estimator. Keep the original mean components of both arms. Predictions can still change the average on a different mix of patients or when clipping is necessary for bounded outcomes. The training moments describe linear combinations before clipping.

## Planned checks

Apply the original combination network and this second fit to the same seven [development collections](pfn_residual_calibration_2026-12-19.md). Use the original forecasts, calibration of just the contrast, calibration of both quantities and an intercept-only multiplier for comparison. The study-dependent correction to both is the main proposal. Evaluate the error of the centered effect first. Also check error of the average, error and calibration in each arm and spurious benefit variation on constant-effect studies. Where a study predicts little variation, measure the actual gains as a group. These results cannot demonstrate reliability for a new site. The [reserved comparison](pfn_reserved_histories_2026-12-19.md) has its own protocol and primary estimator.

## Results

The original combination remains the better choice here. The following errors give equal weight to each of 4,392 supported development studies. Binary errors are percentage points. Continuous errors use the noise scale. RMST errors are percentages of the time horizon. Arm calibration compares predictions with the true conditional means in groups of similar predictions.

| Outcome | Version | CATE | Within study | ATE | Arm error | Calibration 0 / 1 |
|---|---|---:|---:|---:|---:|---:|
| Binary | Original | 5.647 | 5.065 | 2.498 | 6.560 | 2.598 / 2.597 |
| Binary | Both corrections | 5.664 | 5.083 | 2.500 | 6.592 | 2.667 / 2.659 |
| Continuous | Original | .289 | .249 | .146 | .333 | .118 / .115 |
| Continuous | Both corrections | .295 | .256 | .146 | .334 | .119 / .116 |
| RMST | Original | 5.766 | 5.004 | 2.864 | 6.057 | 2.499 / 2.762 |
| RMST | Both corrections | 5.792 | 5.033 | 2.866 | 6.052 | 2.466 / 2.719 |

The direction for CATE was the same giving each collection equal weight. Altering just the contrast gave essentially the same CATE performance as altering both quantities. A single multiplier per endpoint left binary and continuous error nearly unchanged and worsened RMST. On constant-effect cases the study-dependent adjustment increased spurious variation from .68 to .72 points for binary, .058 to .062 for continuous, and .96 to 1.18 points for RMST.

### Why rescaling has limited reach

Consider grouping studies using the [predicted spread in the context](../oci/representation_lab/spread.py) alone. In the group with the smallest apparent signal, there was still appreciable *true* variation. How much of it could we recover even if we knew the best linear correction in hindsight? With a common slope across studies in that group, after centering separately within each study, the largest possible fractional gain is $C^2/(V\operatorname{Var}(d))$. Here each moment is averaged over the same set of studies. The calculation allows unbounded predictions, with no clipping. This is a diagnostic computed after scoring.

| Outcome | Studies with smallest signal | Predicted SD | True SD | Actual gain | Best common rescaling | Actual gain in strongest group |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 1,793 | .44 | 4.84 | .32% | .40% | 91.76% |
| Continuous | 513 | .014 | .250 | .49% | .52% | 87.37% |
| RMST | 606 | .44 | 5.04 | 2.18% | 2.83% | 90.82% |

The outer groups use context estimates below .04 and at least .30 in model units. These strata combine populations, effect sizes, study sizes and difficulties. A small forecast can be a sensible response to weak evidence even if it misses a large true effect. Stretching such forecasts using a shared multiplier cannot repair an incorrect ordering of patients. The calculation places no bound on the value of finding better measurements or better interactions.

~~~bash
out=lab/reader_work/reliability
python -m scripts.estimator_lab.held_studies "$out"
python -m scripts.estimator_lab.check_spread "$out"
~~~
