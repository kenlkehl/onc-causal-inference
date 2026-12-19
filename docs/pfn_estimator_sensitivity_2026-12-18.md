# What can an observational validation cohort tell us?

A frozen model predicts two expected outcomes per person. We want to know whether its average benefit is plausible, how well each arm is calibrated, and whether differences between patients improve prediction. One treatment and one response per person are available. A censored patient may have only a lower bound on the response.

The [sensitivity calculation](../scripts/estimator_lab/sensitivity_check.py) asks how strong an assumption about treatment choice is needed to support any of those conclusions. It uses a new set of patients. It fits no estimator. The separate [randomized trial check](pfn_estimator_randomized_2026-12-18.md) uses known independent assignment probabilities. It also provides [bounds under incomplete survival follow-up](pfn_estimator_followup_2026-12-19.md).

## Assumptions and limits

* Define the treatments, baseline, patient population, prediction time, response direction and horizon in advance. Responses under one person's treatment must be well defined and unaffected by other patients' assignments. The factual outcome must agree with the potential outcome for that treatment.
* Fix all models using other patients. For each new patient fix the two predictions and a nominal probability $p_i$ of treatment given their pretreatment information. No treatment or outcome data for these new patients may enter those fits. Require independent patients conditional on the information used to predict. Site or prescriber dependence and matched treatment allocations require other inference methods.
* Assume the **true** probability $e_i$ of receiving treatment conditional on that information and **both potential outcomes** satisfies

$$
 \frac{1}{\Gamma}\le \frac{e_i/(1-e_i)}{p_i/(1-p_i)}\le\Gamma.
$$

This is a sensitivity assumption about selection, related to [marginal sensitivity models](https://arxiv.org/abs/1711.11286). A propensity model with excellent calibration on observed variables does not verify it. The factor must cover both unmeasured selection and error in the externally fitted probability. At a nominal probability of 0.5, $\Gamma=1.5$ allows true probabilities from 0.4 to 0.6. No specific value is recommended. Independent Bernoulli randomization with known probabilities supports $\Gamma=1$. An ordinary observational study rarely warrants that choice.
* Specify known bounds on **both** potential responses. For binary outcomes these are 0 and 1. For continuous responses they must follow from the definition of the outcome. The smallest and largest observed responses cannot justify them. For survival they are 0 and the chosen horizon. When a patient is followed for $u$ days and censored before the horizon $h$, the restricted time is in $[u,h]$. This allows censoring related to prognosis. Retain all such patients. If there was follow-up to $h$ or a known earlier death the interval collapses to a point.

Without credible restrictions on selection, two mechanisms can agree on every recorded quantity and give [different causal effects](pfn_estimator_two_reports_2026-12-18.md). A wide interval means that this procedure cannot resolve the question under the stated assumptions. These are sufficient conditions and conservative intervals. Absence of a conclusion is compatible with a useful model.

## Calculation

For one arm with prediction $b_{ia}$, the inverse-probability weighted residual is

$$
 Z_{ia}=\frac{1\{A_i=a\}(Y_i-b_{ia})}{P(A_i=a\mid X_i,Y_i(0),Y_i(1))}.
$$

Here $X_i$ includes the information fixed for prediction. Given that information and both potential outcomes, averaging over treatment gives $Y_i(a)-b_{ia}$. Averaging over responses gives the error of the predicted conditional mean with sign truth minus prediction. For the effect, subtract the two residuals. Only one term per person is nonzero.

The odds bound gives treatment probabilities between $p_i/[p_i+\Gamma(1-p_i)]$ and $\Gamma p_i/[\Gamma p_i+1-p_i]$. The corresponding control probabilities are their complements. For each observed patient, take the smallest and largest residual at the corners of their factual response and probability intervals. For a linear score $c_i+w_i Z_i$, multiply by the signed weight, reversing the interval for negative weights. Average the endpoints. The resulting **score range** contains the full-data estimate that would be computed at the true probabilities. It includes no sampling allowance. Its endpoints can represent different hypothetical worlds for different scores.

The **interval** expands that score range on both sides by

$$
 \frac{1}{n}\sqrt{\frac{\log(2/\alpha)}{2} \sum_i (w_i R_i)^2}.
$$

$R_i$ bounds the possible range of $Z_i$ over either treatment and every allowable potential outcome, before seeing treatment or outcome. For the effect take the union of the two signed arm ranges. Hoeffding's inequality at the true assignment law gives pointwise coverage of at least $1-\alpha$. The reported interval contains that hypothetical confidence interval even though the actual assignment law is unknown. There is no claim of simultaneous coverage for separate bins, model comparisons or data-dependent choices.

For a frozen prediction $b_i$, compare it with a second prediction $r_i$. Set $w_i=b_i-r_i$. The average of $w_i^2+2w_i Z_i$ estimates the reduction in mean squared error. This identity holds for either arm or the benefit. Using the model's own mean as $r_i$ isolates the value of predicting different benefits for different people. A positive lower endpoint supports improvement on that scale. The quantity is in squared response units. Its denominator for a percentage improvement in true heterogeneity would require further information.

## Use

Use the same files as for the [trial check](pfn_estimator_randomized_2026-12-18.md). For a sensitivity calculation the probability field now contains the externally fixed nominal probability. Supply a prespecified factor for each analysis.

~~~bash
python -m scripts.estimator_lab.sensitivity_check predictions.json observed.jsonl sensitivity.json --assume-odds-factor 1.5
~~~

For bounded continuous outcomes add the prespecified lower and upper limits with `--bounds`. For survival, supply an event indicator in each observed row. Use the same units as the horizon. The default pointwise error probability is 0.05. Include a separate frozen reference file with `--reference`. Neither the endpoint labels nor the analysis of treatment assignment can come from a synthetic oracle.

For each arm and the effect, inspect the interval for mean error, slope, calibration groups and gain over constant prediction. A well-calibrated model should have mean error near zero and slope near one when its predictions vary. A wide interval covering those values establishes little. The procedure supplies no patient-level guarantee.

The [tests](../tests/test_estimator_sensitivity.py) reproduce the complete randomized calculation at factor one, enumerate all corners of the probability and incomplete-follow-up intervals in a four-person study, and check changes of units and constant predictions.
