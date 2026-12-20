# When a constant relative effect changes absolute benefit

December 20, 2026 · Binary outcome study · Synthetic data

Imagine a treatment halves risk in two groups. Risk moves from 4% to 2% in one group and from 40% to 20% in the other. The ratio is the same. The absolute changes differ by a factor of ten. A variable that predicts prognosis can therefore tell us about absolute benefit even when the treatment coefficient on another scale stays fixed.

The [hybrid estimator](pfn_estimator_training_2026-12-18.md) includes regressions on both the risk and log odds scales. We want to know if learning the shape of the relationship between risk level and treatment benefit can improve its forecasts. We also want to know whether it can retain genuine treatment interactions that have little relationship to background risk.

## A one-dimensional prediction problem

Write $p_0(x)$ and $p_1(x)$ for the two conditional risks, $z=(p_0+p_1)/2$ for their midpoint and $d=p_1-p_0$ for the contrast, positive for a higher risk on treatment. The midpoint treats the two arms symmetrically. Each of four assumptions about common treatment effects defines a different curve $d(z)$.

| Family | Common parameter | Risk difference |
|---|---|---|
| Additive | Risk difference $k$ | $k$ |
| Event risk ratio | $k=\tanh(\log(p_1/p_0)/2)$ | $2kz$ |
| Non-event risk ratio | $k=\tanh(\log((1-p_0)/(1-p_1))/2)$ | $2k(1-z)$ |
| Odds ratio | $k=\tanh((\operatorname{logit}p_1-\operatorname{logit}p_0)/2)$ | $4kz(1-z)/(1+\sqrt{1-4k^2z(1-z)})$ |

The odds expression follows from $p_1(1-p_0)=z(1-z)+d/2+d^2/4$ and the corresponding expression with $-d/2$ in the opposite direction. Taking the difference divided by the sum of these two products gives $k$. Solve the quadratic and choose the branch continuous at zero. If a risk ratio would push either risk outside $[0,1]$, the calculation uses the nearest feasible midpoint. The two non-event and event families exchange roles if the coding of the outcome is reversed.

With one observed outcome per person we need an estimate of which curve the data support. For a context patient, use the [three-fold regression](../oci/estimator_lab/adjustment.py) to estimate the two risks, their midpoint $z_i$, the probability of treatment $e_i$ and the marginal outcome $m_i=(1-e_i)\hat p_{0i}+e_i\hat p_{1i}$. The patient's own response is held out from fitting these regressions. Define $r_i=A_i-e_i$ and $u_i=Y_i-m_i$. With the true treatment probability and a fixed response regression, the conditional mean of $r_i u_i$ is $e_i(1-e_i)$ times the difference of the two conditional observed means. To interpret those as causal requires consistency, exchangeability given the inputs and overlap. If the chart hides a common cause, fitting a curve to the observed contrast can absorb confounding.

Score a proposed curve $f$ by its reduction in residual loss against zero,

$$
\ell(f)=\frac{\sum_i r_i u_i f(z_i)-\tfrac12\sum_i r_i^2 f(z_i)^2}{s^2}.
$$

Here $s^2$ is the observed mean squared residual after regressing $u$ on $r$ through zero, with a floor of .015. The [implementation](../oci/representation_lab/risk_shape.py) averages the curves using weights proportional to $\exp(\ell)$ times a discrete prior. Give each family a quarter of the initial mass. Within each use a grid of 257 parameter values over $[-1,1]$. Allocate mass according to the change in the average risk difference across adjacent grid cells, multiplied by a zero-centered Gaussian density with standard deviation .16 on this average. Normalize within family. This puts the four alternatives on approximately the same scale of expected benefit.

These weights describe fit under a working loss. Correlated predictions, errors in estimating risk, unequal treatment probabilities and heteroscedastic residuals can all distort them. The exercise concerns **prediction of the absolute risk difference**. A large weight on a particular curve cannot establish that the actual biological effect acts on that scale.

## Preserve other sources of variation

The pre-existing reference combines predictions for the average outcome, prognosis, average effect and departures from that effect. It has up to 512 context patients as anchors to define averages. Let $D$ and $Z$ denote the combined contrast and midpoint before separate truncation of the two arms. Bound $Z$ in $[0,1]$. On those anchors regress the centered $D$ on the centered columns $Z$ and $Z(1-Z)$ using a ridge penalty of .25 on the summed loss. Subtract that fitted relationship and keep the residual. Add the new estimate of the risk-dependent difference to that residual. The choice to preserve the residual can retain unrelated effect modification. It can also preserve noise or remove a genuine interaction correlated with the fitted risk.

A separate calculation keeps the mean of **each arm on the anchors** equal to the mean from the original bounded predictions.

1. Shift the new contrasts and truncate them to $[-1,1]$ to give the required mean difference.
2. For each contrast $d$ a feasible midpoint lies between $|d|/2$ and $1-|d|/2$. If the desired average midpoint is outside the average of these intervals, shrink the contrasts toward their mean until the target is feasible.
3. Shift the midpoints together, clipping each to its own allowed interval, and match the target mean by bisection.

This preserves a constant difference and avoids variation caused solely by truncating one arm. It can alter the predictions for high- and low-risk patients. The population of new patients can also have a different average effect from the anchors. [Tests](../tests/test_risk_shape.py) cover boundaries, symmetry, recovery with reliable measurements, invariance to unrelated prediction rows and exact agreement with the original comparator.

The main comparison is the original hybrid against the version that retains the residual and replaces the risk relationship. Also examine an equal blend of the two, the curve alone, a common difference and the bounding step alone. Include the unadjusted arm means. All fits use the same study observations.

## Studies with observed treatment and response

The [simulation](../scripts/estimator_lab/risk_profiles.py) selects eight binary characteristics from the full measurement set for each design. Eligibility depends on the context alone. Each group needs at least 1.5% of the population. A combination of main effects and a product determines prognosis. The observational treatment policy shares both a main effect and this interaction. Randomized allocation uses the same expected treatment frequency. The two assignments use the same uniform draws and the same potential risks. Outcome simulation uses a separate uniform draw per person shared across the paired cases.

The nine cases are zero effect, a constant nonzero risk difference, a common odds multiplier, a common risk multiplier, a common non-event multiplier, a step in benefit with risk, and differences involving a separate single characteristic, pair or triple. The latter effects use capped products of centered factors. These products can have lower-order signals. Intervention labels can reverse, and the levels of risk, magnitude of the effect and expected prevalence of treatment vary. Within a design every nonzero case has the same mean effect in the full context. This separates scale from a change in average magnitude. The resulting baseline distributions and spread of benefit can differ.

* **Direct measurements.** Draw 20 new populations with 16 correlated binary characteristics and eight continuous covariates. Each has nested studies of 1,024, 4,096 and 16,384 patients with the same 1,024 additional people for prediction. Sizes change the evidence while retaining the same effects. The smaller prefixes can have different realized average effects. There are 1,080 conditions, split evenly between the smaller and larger ranges of effects.
* **New clinical mechanisms.** Use the six familiar development populations, each with 4,096 context and 512 prediction patients. Draw two sets of factors per population from the first 40 shared measurements. Only complete fields with two observed levels qualify. No recovery diagnostic, field name or identified term is used in sampling. There are 216 conditions. Compare all 78 documented variables in shuffled order with seven learned text views. The [grouped expressions](pfn_context_language_2026-12-20.md) can be compared alone, with local distinctive phrases or with the complementary occurrence measurements. Compare [phrases, dates and trajectories](pfn_learning_without_trials_2026-12-20.md) with and without the extra 144 coordinates. Historical treatment supervision provides a 144-column text reference. Results apply to the favorable case where there are often distinctive words for the binary observations.

We checked variation and [distance to a constant effect](pfn_binary_signal_2026-12-19.md) in the synthetic designs before fitting. The observations in a testis cancer population were less prevalent than in the other cohorts. This led to the 1.5% eligibility rule in place of the original 4% threshold. We chose the model and evaluation before scoring its predictions. The clinical populations and what their text encodes have been studied extensively. Count these results as exploratory. No reserved patients or sealed data enter this comparison.

## Reproduction

The [driver](../scripts/estimator_lab/risk_experiment.py) freezes input hashes, source, trained weights, cases and readers. Each worker takes an index or a list of disjoint indices. Completed rows can be reused. Reports check paired labels and outcome hashes, risk differences at each sample size, equality of targets between policies and the squared-error identities. The [study tests](../tests/test_risk_profiles.py) include exact link functions, equal mean differences, nested samples and corruption detection.

~~~bash
for panel in formula clinical; do
    d="lab/reader_work/risk_$panel"
    task=(python -m scripts.estimator_lab.risk_experiment "$panel" "$d")
    digest=$("${task[@]}")
    if [[ $panel == formula ]]; then
        ids=({0..19})
    else
        ids=({0..5})
    fi
    "${task[@]}" --frozen "$digest" --indices "${ids[@]}"
    "${task[@]}" --frozen "$digest" --report "$d/summary"
done
~~~
