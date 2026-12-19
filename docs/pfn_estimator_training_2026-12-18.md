# How a study trains a predictor without revealing its causal formula

December 18, 2026 · Research branch `research/pfn-estimator-lab`

The model predicts two conditional means for a new patient. The difference estimates how much their expected outcome changes with treatment. Averaging those differences targets the patients whose records were supplied for prediction. For survival the mean is time alive up to the chosen horizon. The two predictions are in days if the input times and horizon are in days.

Three parts learn at different times.

1. The optional encoder learns from earlier, pre-treatment records. Its input is note text and time relative to the treatment decision. A vocabulary and a transformation of learned features travel with the weights. See the [feature-learning protocol](pfn_estimator_feature_learning_2026-12-18.md).
2. Given a new study, a set of statistical estimators fits two response functions using only that study's recorded treatments and factual outcomes. These estimators differ in what they assume about smoothness, interactions and how much evidence a heterogeneous effect requires.
3. A small neural network trained across separate simulated studies decides how much weight to give each estimator. It can combine their estimates of the average and the patient-specific differences separately. It never receives a patient's true effect or a description of the study's generating mechanism.

This is a hybrid research model. It has a learned encoder and a learned combination rule, with explicit regression and interaction search inside the study. The distinction matters when comparing the results with those of the repository's large tabular transformer.

## How a single observed outcome supplies a training signal

Each training example consists of a context and a separate sample from the corresponding synthetic population. Treatment choice in the context may depend strongly on patient characteristics. Follow-up in that context may end early. In the separate sample each patient receives an independent fair randomized treatment and contributes **one observed outcome**. For survival it is their observed restricted time under that assignment with complete follow-up to the horizon. These extra observations exist only for fitting across studies. A new deployment study needs no such randomized sample.

Let $b_0,b_1$ be reference predictions constructed entirely from the context, $A$ the randomized assignment and $Y$ its recorded response. Define

$$
 Z_M=\tfrac12(b_0+b_1)+Y-b_A,\qquad
 Z_D=b_1-b_0+2(2A-1)(Y-b_A).
$$

Conditioning on context and covariates and averaging over the two assignments gives $E[Z_M]=(\mu_0+\mu_1)/2=M$ and $E[Z_D]=\mu_1-\mu_0=D$. These equalities hold even if the reference predictions are wrong. The reference helps reduce the sampling noise. Replacing the coin flip with an observational assignment probability of unknown value breaks this argument.

For proposed midpoint $m$ and difference $d$, the expressions $m^2-2mZ_M$ and $d^2-2dZ_D$ have expectations equal to squared prediction error minus constants independent of the predictions. The same identity holds for squared errors of averages, using sample means of predictions and labels. The fitting code stores the cross-products needed to evaluate these expressions, keeping simulated response functions and both potential outcomes out of the fitting files. The construction is related to [doubly robust regression for heterogeneous effects](https://arxiv.org/abs/2004.14497).

The default objective sums squared errors with weights 1 for the patient midpoint, 0.45 for the mean midpoint, 1 for the patient treatment contrast, and 0.8 for the average contrast. In particular, the average of the two arm-specific squared errors equals the midpoint error squared plus one quarter of the contrast error squared. The objective therefore values both arms and places extra weight on learning the difference. Outcomes are scaled by the context SD for continuous endpoints and by 0.4 of the possible range for bounded outcomes. This is a training convention. Reported predictions remain in the original units.

## How the combination is learned

A context produces a small vector describing the observed arm sizes, outcome distribution, missingness, and evidence of relationships between measurements, treatments and outcomes. It also summarizes disagreements among the regressions. No aspect of the query cohort is used to choose the weights. The predicted mean of a candidate on a fixed subset of context covariates defines its anchor. Patient deviations are measured around this anchor.

The network returns four sets of nonnegative weights, each summing to one. These select the midpoint anchor, midpoint deviation, treatment contrast anchor and contrast deviation. The implementation averages three random initializations of each of a linear gate, a 24-unit network and a 40-by-20-unit network. All use the same endpoint-aware input and separate validation studies for early stopping. Dropout is off for prediction.

The result is converted back to two arm means. Final binary risks and RMST fractions are bounded to $[0,1]$. Fitting uses the quadratic objective **before** this last clipping step. The evaluator scores the actual bounded predictions, including any changes to their difference. The model predicts a conditional mean difference, with no assurance of a correct effect for an individual or of calibrated patient-level uncertainty.

## Which study estimators can receive weight

Many regressions share a set of candidate functions. These include standardized columns, missingness, nonlinear transformations, and products. If provided with a dense block, the algorithm can also look for independent components or outcome-related projections learned within the study. The text encoder can supply its already oriented coordinates directly. Orientation comes from auxiliary records.

The sparse regressions adapt the [sum of single effects approach](https://academic.oup.com/jrsssb/article/82/5/1273/7056114) to two simultaneous arm slopes. A component can pick a shared predictor, unequal slopes or opposite slopes. It can also stay unused. Multiple variance scales allow weak and strong associations. The two arms share information about prognosis. A predictor with a common log-odds slope can change absolute benefit when baseline risk changes, even in the absence of a treatment interaction on the log-odds scale.

Other candidates predict a common level, separate unadjusted arm means, densely regularized prognosis, or a treatment contrast from residuals. The latter uses a version of the [R-learner criterion](https://arxiv.org/abs/1712.04912). With observed covariates $X$, treatment probability $e(X)$ and marginal response $m(X)$, one searches for a function $t$ with low

$$
 E[(Y-m(X)-(A-e(X))t(X))^2].
$$

With correct nuisance functions this criterion penalizes conditional contrast errors in proportion to $e(X)(1-e(X))$. Precision falls where one arm is rare. Three-fold fitting keeps each patient's assignment and outcome out of the nuisance fit used for that patient. Some candidates recenter their two predicted means with a normalized inverse-weighted residual correction. Neither the residual step nor recalibration can restore unmeasured adjustment information.

### Searching interactions

The algorithm scores pairs directly even when both marginal associations are zero. In the expanded version, up to 84 dimensions receive a real-valued triple scan. For wider matrices, a second pass uses thresholded coordinates and bit counts to examine every triple for association with the treatment, response or a residual contrast. The selected terms are refitted jointly on signed and continuous versions. The screening budget uses the number of functions searched, including those not retained.

A separate pass nominates products of strong treatment and prognosis predictors. For example, if those patterns are $X_1X_2$ and $X_2X_3$ with $X_2$ a fair sign, their product recovers $X_1X_3$. This can reveal an interaction whose effect cancels against treatment selection in a raw screen. [An exact example](pfn_estimator_geometry_2026-12-18.md) shows how the cancellation happens.

This search has limits. Passing every thresholded triple through a score does not guarantee that all smooth three-way functions will be recognized. An interaction of three underlying traits can involve many observed columns. The feature extraction work tries to make those underlying traits easier to learn. Products of previously learned nonlinear predictors can involve more than three measured columns.

### What happens with censoring

For the expanded estimator, write time in units of the horizon. Let $\tilde T=\min(T,C,1)$, $N_T$ indicate an observed event by time $t$ and $R(t)=1\{\tilde T\ge t\}$. For fixed treatment and covariates, let $\hat G(t)$ be fitted censoring survival, $\hat\lambda(t)$ the fitted event hazard and $\hat r(t)$ the fitted expected remaining time up to 1 conditional on surviving to $t$. The observed-data signal is

$$
 Z=\hat r(0)-\int_0^1\frac{\hat r(t)}{\hat G(t)}
 \left[dN_T(t)-R(t)\hat\lambda(t)\,dt\right].
$$

Under conditional independent censoring with sufficient support, the conditional expectation is the true restricted mean when the event model is correct, because the bracket then has mean zero. If censoring survival is correct, the expected integrand is $\hat r(t)S(t)(\lambda(t)-\hat\lambda(t))$. Apply $\hat r'=\hat\lambda\hat r-1$ and integrate the derivative of $S(t)\hat r(t)$ to obtain the same result. The argument uses continuous times. This is a form of [doubly robust censoring adjustment](https://pubmed.ncbi.nlm.nih.gov/22550646/) with a [survival loss transformation](https://escholarship.org/content/qt34q5781d/qt34q5781d.pdf#page=6).

Event and censor models are fitted in other folds within each arm. They use piecewise exponential rates with different baseline rates and varying slopes over six time intervals. The conditional mean regression uses the resulting single restricted-time signal. The event step is a working nuisance model. The two arms can have different time profiles. Censor survival is regularized at 0.05 so the largest inverse weight is 20. Where the floor binds, protection from having the correct censor model alone may be lost. The procedure does not cover censoring driven by unmeasured future health. The public prediction function rejects a horizon beyond both-arm empirical follow-up support, except when the estimated survival curve in the corresponding arm has already reached zero. This marginal check cannot establish conditional support.

## Scope of the evidence

The historical PFN, these regressions and the new combination model have different training procedures. The historical PFN used simulated target labels. The new encoder and combination rule use no patient-level counterfactual targets, no oracle nuisance functions, no variable roles and no identifying mechanism flags. Simulators still specify what can happen in training. Comparing frozen development predictions against true synthetic outcomes to choose a model is model selection. Final assessment requires independent diseases and laws.

See the [assessment plan](pfn_estimator_lab_plan_2026-12-18.md) for the three separate error measures, how to read the calibration slopes and why a new population matters.
