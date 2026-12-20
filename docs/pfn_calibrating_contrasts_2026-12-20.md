# Can a study distinguish a real treatment interaction from a prognostic pattern?

December 20, 2026 · Research comparison on unsealed synthetic data

In the [false-response experiment](pfn_spurious_effects_2026-12-20.md), some patients had both a very poor prognosis and a low chance of receiving one of the treatments. The two arm regressions interpreted some of that pattern as a difference in benefit. Even providing all measured confounders sometimes failed. A second risk is that an attempt to correct such effects may erase real differences. We need both controls and positive examples.

## Proposed correction

Split the context patients randomly into thirds. Fit the following on the other two thirds and predict for the unused third and for the new patients. Repeat so that each context patient has one prediction made without their treatment assignment or outcome. The split is made without reference to the assignment.

1. Run the fixed hybrid learned on other studies. This gives a predicted outcome for each treatment and a proposed benefit $d_1$ for each patient.
2. Fit boosted trees separately in the two treatment groups. This provides a second proposed benefit $d_2$. For example, a change in treatment benefit at an unknown threshold may be easier to represent as a tree split.
3. Independently of which contrasts look good, fit a classifier for treatment $\hat e(X)$ and a regression for the observed response $\hat m(X)$, using the same tree settings on the combined study. Clip treatment probabilities at .035 and .965.

Each tree fit uses 80 boosting steps, up to seven leaves, at least 25 observations per leaf, learning rate .08 and L2 penalty 4. The [implementation](../oci/representation_lab/residual_projection.py) uses no study labels or simulation answers.

We want an estimate of how much to trust the two proposed differences. The study's fitted effect is

$$
g(X)=c+b_1d_1(X)+b_2d_2(X),\quad b_1,b_2\ge 0,\quad b_1+b_2\le 1.
$$

The constant $c$ is free. The study can reduce the variation of a proposed effect to zero while keeping a nonzero average difference. It cannot amplify either predictor beyond its original magnitude. Use the held-out factual observations to choose the weights that minimize

$$
\sum_i \frac{[Y_i-\hat m(X_i)-(A_i-\hat e(X_i))g(X_i)]^2}{\hat e(X_i)(1-\hat e(X_i))}.
$$

The code removes the constant by weighted projection and checks the interior and all three edges of the triangle for the exact minimum. The weights are fitted parameters. A separate sample of patients with known simulated means is needed to assess them.

For an individual arm outcome, we also need the average response under current treatment choices. Fit a second combination to the held-out responses with a free intercept and nonnegative weights summing to one. The three predictions are the pooled response $\hat m$ and the two sets of arm predictions, each mixed according to $\hat e$. Let the resulting regression be $M(X)$. For each new patient predict arm $a$ by $M(X)+(a-\hat e(X))g(X)$. Average the three fold forecasts. Clip bounded outcomes to their possible range after averaging.

## What the criterion can recover

Assume the measured history $X$ suffices to adjust for treatment choice, treatment is consistent and both assignments are possible. For now assume an observed response with finite second moment. Let $p$ be the true treatment probability, $m$ the true mean observed outcome and $\tau$ the true difference between conditional arm means. Consider a fresh patient at the same $X$, with the fitted functions held fixed. Writing $r=A-\hat e$ and $u=Y-\hat m$ gives

$$
E[r(u-rg)\mid X]=p(1-p)(\tau-g)+(p-\hat e)\{m-\hat m-(p-\hat e)g\}.
$$

This follows by substituting $Y=m+(A-p)\tau+\epsilon$ with $E[\epsilon\mid X,A]=0$. When $\hat e=p$, the population objective above differs from $E[(\tau-g)^2]$ only by terms constant in $g$. The free intercept then matches the population mean treatment effect even if the variation is imperfect. Dropping the denominator instead weights squared error by $p(1-p)$, emphasizing people with more treatment overlap. The inverse weighting is attractive for our population target, but it also gives more influence to noisy observations. If both fitted functions miss an important common cause, the second term in the identity can support a false effect.

There is a separate limit when the chart itself omits the relevant feature. Even perfect estimation of $P(A=1\mid X)$ cannot identify a causal contrast from $X$ without the adjustment assumption. A projection that predicts held-out observations better can preserve this bias. Further, the effect of averaging the three fitted models on new patients is outside the single-prediction identity. Bounded predictions after clipping need not match the projected mean exactly.

For survival the response is restricted time as a fraction of the horizon. Within each training portion we use the hybrid's cross-fitted [adjusted response](../oci/estimator_lab/censor.py). To score the unused third we fit event and censoring models only in its complementary training portion, then apply them to the actual treatment and follow-up in the unused third. The probability argument requires that the response after this adjustment has the correct conditional mean. Incomplete histories, dependent censoring, limited follow-up, working model error and capped weights can all violate this requirement. Reports include both treatment-independent and differential loss to follow-up. The estimator returns time in the supplied units.

## Comparisons specified before the projection runs

**The main comparison is the full projection against the unchanged hybrid.** Also compare the average of three reduced-data hybrid fits, the analogous average of separate treatment trees and an equal blend of the projection and the original hybrid. Other variations keep the same marginal response fit and change only the contrast. They use a single constant, a shift of the original hybrid difference, a shift and scale for that difference, or the full combination with overlap weighting. These controls distinguish changes in prognosis from changes in the estimation of treatment effects. The protocol records every alternative, including reductions in accuracy.

* **Replays.** Six synthetic oncology populations, each with 4,096 context patients and 512 query patients. Use the full table of 78 variables and a second representation with the learned text and numeric features. Include binary and graded causes of selection. Use zero and constant effects, one-, two- and three-factor subgroups, a parity effect and a smooth interaction. The two-factor subgroup has both weak and strong contrasts. Cross with two assignment rules and all three outcome types for 576 conditions. These cases were used to diagnose the problem.
* **Independent test of the proposed correction.** Generate 24 [new populations](../scripts/estimator_lab/projection_population.py) with 3,072 or 6,144 context patients and 1,024 query patients. The four patterns of selection and prognosis are a curved continuous surface, two conditions with a curved boundary, the product of three signs, and a sum of many small terms. Each population has 48, 96 or 128 correlated measurements. The two views contain the original variables and an invertible rotation of the standardized measurements. Selection and random assignment have the same expected rate. Effects are zero, constant, aligned with selection, confined to a different small group, a separate three-way sign interaction or a smooth response. All three outcome types and both treatment rules give 864 conditions. These populations are independent of the examples above and of training. They share a simulation design, and their paired conditions reuse people and random draws.

For the new survival distributions, a patient with mean restricted time $\mu$ on a unit horizon reaches the horizon with probability $s\mu$. Conditional on an earlier event, its time follows a beta distribution with mean $(\mu-s\mu)/(1-s\mu)$. The mixture therefore has mean $\mu$. Both $s$ and the beta concentration depend on the patient's features. This produces survival patterns without specifying a common hazard ratio.

Calculate root mean squared errors for the patient and average effects and for each arm. Arm calibration is the root mean squared difference in groups of similar predicted risks, using up to ten equal-frequency bins with ties kept together. Report the predicted variation when the effect is constant and the improvement in centered patient error over a constant prediction when it varies. Separately report errors in the original uncommon pair and the independently generated subgroup. To quantify sensitivity to population selection, resample whole populations 4,000 times in pairs, stratifying the new populations by selection family and study size. These ranges describe simulated variation for this specific comparison. Six oncology datasets and three independent populations per new stratum are too few to establish generality.

## Reproduce

Run from the research branch after preparing the [clinical subgroup studies](pfn_uncommon_benefit_2026-12-20.md). This uses the same GPU solver as the original replays. Patient data and case-level predictions stay outside the evidence archive.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=lab/reader_work/projection
run=(python -m scripts.estimator_lab.projection_studies "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --panel clinical --indices {0..5}
"${run[@]}" --frozen "$key" --panel new --indices {0..23}
python -m scripts.estimator_lab.projection_summary "$out" --frozen "$key"
~~~

The [projection tests](../tests/test_residual_projection.py) cover the constrained solver, overlap and population targets, treatment coding, restriction horizons, data separation and independence of predictions from other patients in the query. The [simulation tests](../tests/test_projection_studies.py) check identical information in both representations, exact mean survival time by quadrature and isolation of simulation answers from the estimator.
