# Estimating prognosis and finding an interaction in a rotated clinical representation

December 20, 2026 · Randomized binary studies in simulation

The [rotation experiment](pfn_ambiguous_axes_2026-12-20.md) estimated which participants had a higher response to treatment without allowing them to have a better or worse prognosis overall. If we want an accurate forecast for **each treatment**, we need to model prognosis. It may also affect our ability to discover treatment differences. This test keeps the historical representation and its remaining uncertainty fixed. We add a common risk model and examine how much further we can improve by searching more possible directions inside the uncertain pairs.

## Why learn common risk in a randomized trial?

For patient characteristics $X$ and binary treatment $A$ assigned with fixed probability $p$, let $\mu_a(X)$ denote the expected response under arm $a$. Write $m(X)=(1-p)\mu_0(X)+p\mu_1(X)$ and $\tau(X)=\mu_1(X)-\mu_0(X)$. Given randomization and consistency,

$$
Y=m(X)+(A-p)\tau(X)+\epsilon,\qquad E[\epsilon\mid A,X]=0.
$$

For any fixed function $f$ and proposed direction $g$, the expected value of $g(X)(A-p)(Y-f(X))$ is $p(1-p)E[g(X)\tau(X)]$. Subtracting $f$ can change the precision of this calculation without changing its mean. In fact the contribution to the second moment from the two conditional means is proportional to

$$
g(X)^2[(1-p)(\mu_1(X)-f(X))^2+p(\mu_0(X)-f(X))^2].
$$

The minimizing $f$ is $(1-p)\mu_1+p\mu_0$, which equals $m$ at equal randomization or when there is no effect. This suggests that an estimate of prognosis can help especially with a small treatment difference on a much larger background of variation. With an unbalanced trial the two expressions can differ. For selective treatment neither statement with a constant $p$ is generally valid.

## What we fit

In the [estimator](../oci/representation_lab/oriented_trial.py), regress arm-centered outcomes on arm-centered coordinates with a small ridge penalty. Downweight the fitted variation if little exceeds the expected contribution from fitting noise. With $d$ coordinates, residual variance estimate $s^2$ and sum of squared fitted deviations $T$, multiply the coefficients by $\max(0,1-(d-2)s^2/T)$ for $T>0$. This is a working shrinkage rule for correlated regressors and binary outcomes.

Use four folds to obtain prognostic predictions for each study patient using a model fitted on the other folds. Subtract these predictions, estimate two arm intercepts with the remaining responses and apply the same angular search as in the earlier experiment to the residual difference. Weight treatment residuals by their empirical assignment frequency. For a new patient, predict both arms with the adjusted intercepts and the same prognostic trend estimated from the whole trial. Allocate the centered treatment deviation $t$ to the two arms as $-pt$ and $(1-p)t$. Clip risks to the probability range. Clipping can change the difference, including with the same additive effect for every patient.

Compare six procedures. The original four-angle model has one intercept per arm. The common prognosis model estimates both intercepts and a shared risk trend. The next three add treatment variation with one, four or eight equally spaced orientations inside each detected pair. The final model uses the original directly measured coordinates, the prognosis model and the one-angle search. All versions that search for variation include continuous terms and signs, and products of one to three coordinates. They receive no true risk model, modifier indices, effects, assignment probabilities or potential outcomes.

## Study design

Replay the 24 populations with variable prognosis from the preceding study, verifying the complete treatment scores of the earlier model against its archived predictions. All 32 latent measurements vary in pairs across 16 historical populations. Use the same historical records, study patients, outcomes and clinical queries in every comparison.

Repeat on 24 new populations in which the first 16 measurements vary in pairs and the other 16 vary independently across historical groups. Add a nonlinear component to the prognosis and allow it to share factors with the treatment effect. Compare zero and constant additive effects, one odds multiplier, one smooth modifying characteristic, a pure three-way interaction and a sum of effects of orders one, two and three. Draw the treatment frequency between .2 and .8. Vary effect magnitude and direction across repetitions. Use 20,000 people per treatment study with 2,048 new patients. Multiple conditions share the same people.

The primary question concerns recovery of individual variation under the three-way interaction. We also compare overall contrast, average effect, both risks and calibration within groups. A new clinical representation need not behave like an invertible, low-dimensional linear mixture of independent Gaussian variables. No results on these simulations establish performance with selective treatment.

~~~bash
d=lab/reader_work/oriented
python -m scripts.estimator_lab.oriented_trial "$d" {16..63}
python -m scripts.estimator_lab.oriented_trial "$d" --report "$d/summary"
~~~

## Results

Adding a model of prognosis made the two arm estimates much more accurate. The finer search helped with the interaction. The first table gives **within-study recovery of treatment variation** at 20,000 patients, as a percentage. These include exactly the same patients, assignments and responses within each row. The last column has the same fitted risk adjustment as the three columns to its left.

| Study and treatment difference | Original, 4 angles | Adjusted, 1 angle | Adjusted, 4 angles | Adjusted, 8 angles | Measured inputs |
|---|---:|---:|---:|---:|---:|
| Replay, 5-point interaction | 14.2 | 3.5 | 19.1 | **35.2** | 88.9 |
| Replay, shifted thresholds | 13.4 | 7.1 | 14.5 | 15.8 | 18.1 |
| Replay, smooth interaction | 19.9 | 10.3 | 24.0 | 28.0 | 48.1 |
| New, 3-way interaction | 57.8 | 29.8 | 58.2 | **66.8** | 94.5 |
| New, several effects | 13.6 | 12.3 | 14.1 | 16.9 | 26.5 |
| New, one modifier | 84.5 | 75.9 | 83.7 | 84.4 | 85.7 |
| New, shared odds ratio | 18.2 | 32.7 | 32.7 | 32.7 | 32.9 |

The two panels have different measurements, mechanisms and effect sizes. The higher average recovery in the new population cannot be assigned entirely to the number of ambiguous directions. Recovery is still very limited for problems with **several simultaneous interactions**. Even with measured inputs, a method that considers one product at a time recovered only 26.5% in those cases.

### Forecasts and calibration

Root mean squared errors are in probability points out of 100. The table includes the constant and zero effects. The calibration columns compare predicted and true means in groups, separately by trial and arm.

| Trials | Method | CATE | ATE | Arm 0 / 1 | Calibration 0 / 1 |
|---|---|---:|---:|---:|---:|
| Replay | Original | 5.30 | .97 | 14.26 / 14.26 | 2.76 / 2.76 |
| | Common trend | 5.70 | .90 | 4.17 / 4.17 | 2.19 / 2.18 |
| | Adjusted, 4 | 5.23 | .91 | 4.02 / 4.03 | 2.16 / 2.16 |
| | Adjusted, 8 | 5.11 | .91 | 3.98 / 3.99 | 2.16 / 2.16 |
| | Measured | 4.72 | .89 | 3.88 / 3.88 | 2.13 / 2.15 |
| New | Original | 3.53 | .69 | 14.44 / 14.32 | 3.90 / 3.79 |
| | Common trend | 5.31 | .67 | 5.77 / 5.79 | 2.16 / 2.19 |
| | Adjusted, 4 | 3.47 | .65 | 5.44 / 5.41 | 2.08 / 2.10 |
| | Adjusted, 8 | 3.28 | .65 | 5.41 / 5.39 | 2.08 / 2.10 |
| | Measured | 2.55 | .66 | 5.32 / 5.30 | 2.07 / 2.09 |

Going from four angles to eight in the adjusted model lowered pooled CATE error in 23 of 24 replay populations and 18 of 24 new ones. ATE error fell in only 10 of 24 each. Grouped calibration deserves caution. Combined arm prediction error was lower with the adjusted eight-angle model than with the original model in all 48 populations. Grouped calibration improved in just six of 24 replay populations and 19 of 24 new populations despite a large decrease in the average squared calibration error. The original model can get a small calibration error while predicting essentially the same risk for most people.

On exactly zero effects the adjusted eight-angle model produced a within-trial benefit standard deviation of .13 and .05 points. On a common nonzero risk difference this rose to .50 and .33 points. The common-trend model itself gave .50 and .32. Clipping linear predictions to the feasible range can induce variation even when the treatment model does not predict any. That makes the parameterization of the two risks relevant even to a study of interaction detection.

All 1,584 sets of predictions passed the comparison checks. The unit of replication is the 48 populations across these two panels.
