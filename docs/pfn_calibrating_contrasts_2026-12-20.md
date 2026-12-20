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

## Should we use the projection?

**I would keep the original hybrid.** Estimating the magnitude of the effect again inside each study made the patient predictions worse on all six comparisons in the new populations. It helped continuous responses in the six clinical replays. That improvement did not generalize.

All 864 new and 576 clinical study conditions passed the follow-up checks. Each had two representations. The arrows go from the original hybrid to the proposed projection. Each number is a root mean squared error, so lower is better. The last column is the paired 95% resampling range for the **change** in CATE error. Positive values indicate harm. Binary errors are in percentage points, continuous errors in standard deviations of response noise, and RMST errors in percent of the study horizon.

| Patients and input | Outcome | CATE | ATE | Arm error | Calibration | Change in CATE error |
|---|---|---:|---:|---:|---:|---:|
| New, table | Binary | 5.02 → 6.59 | 2.30 → 4.76 | 8.69 → 9.07 | 3.75 → 4.88 | .33 to 2.71 |
| New, table | Continuous | .154 → .254 | .067 → .207 | .328 → .329 | .087 → .152 | .071 to .124 |
| New, table | RMST | 4.34 → 6.30 | 1.71 → 4.82 | 8.05 → 8.17 | 3.51 → 4.56 | .86 to 3.02 |
| New, mixed | Binary | 7.69 → 8.16 | 5.49 → 6.07 | 15.54 → 15.62 | 4.84 → 5.21 | .20 to .75 |
| New, mixed | Continuous | .296 → .339 | .218 → .271 | .776 → .781 | .191 → .225 | .025 to .061 |
| New, mixed | RMST | 7.84 → 8.08 | 5.60 → 6.02 | 15.02 → 15.12 | 4.70 → 5.18 | .13 to .37 |
| Clinical, table | Binary | 6.79 → 6.99 | 2.32 → 1.83 | 6.60 → 6.71 | 2.55 → 2.61 | .06 to .32 |
| Clinical, table | Continuous | .263 → .197 | .094 → .044 | .379 → .244 | .109 → .107 | −.094 to −.033 |
| Clinical, table | RMST | 5.91 → 5.95 | 1.96 → 1.67 | 6.78 → 6.31 | 2.50 → 2.61 | −.12 to .21 |
| Clinical, notes | Binary | 7.43 → 7.70 | 2.78 → 2.87 | 8.56 → 8.72 | 2.95 → 3.01 | .21 to .32 |
| Clinical, notes | Continuous | .324 → .302 | .165 → .161 | .551 → .528 | .153 → .157 | −.049 to .001 |
| Clinical, notes | RMST | 7.21 → 7.47 | 2.88 → 3.24 | 9.44 → 9.46 | 2.82 → 3.05 | .10 to .40 |

The table and mixed rows in the new populations contain the same information. Mixing distributes the measurements over many coordinates. The original hybrid itself recovered only −1.6%, −.6% and −5.0% of the variation in benefit there, versus 30%, 52% and 44% on separate variables. Negative recovery means a constant estimate would have been better after removing the study average. Simply keeping the original hybrid leaves a serious representation issue.

### Where did the new method lose accuracy?

**It often got the study average wrong.** A study's mean squared error for the patient effects is the sum of its squared error for the average effect and the mean squared error after removing each mean. With the new tables, the change in the first term accounted for 95% of the increase for binary outcomes, 94% for continuous outcomes and 98% for RMST.

The difference was concentrated in studies where the treatment groups had different initial prognoses. On new tables with randomized treatment, binary ATE error fell slightly from 1.45 to 1.38 points. Under selective treatment it rose from 2.92 to 6.58. Treatment assignment in six of the 24 populations depended partly on the product of three signs, and the same product influenced prognosis. Across all six treatment questions in those selectively treated populations, ATE error increased from 3.00 to 12.10 points for binary outcomes, .090 to .510 for continuous outcomes and 1.40 to 12.14 for RMST.

Averaging the hybrid fits trained on smaller samples kept the corresponding errors at 3.03, .101 and 1.61. Refitting the common shift alone already raised them to 12.11, .510 and 12.12. Dropping inverse-variance weights gave 12.10, .507 and 12.08. In the binary case, the whole projection also worsened grouped calibration for each treatment on the new tables. The errors went from 3.87 to 5.18 points for control and 3.64 to 4.56 for treatment.

One diagnostic keeps the hybrid's estimated average and uses the projection's centered contrasts. Its squared patient error is exactly the hybrid's squared average error plus the projection's squared centered error. This ignores any effect of bounding the two arms. It gave CATE errors of 5.11, .161 and 4.40 on the new tables, all higher than the original hybrid. On the mixed inputs only RMST improved, from 7.84 to 7.78.

### What happened to the differences among patients?

The projection sometimes reduced spurious differences when the effect was constant. In the selectively treated clinical tables, the standard deviation of predicted benefit in those continuous studies fell from .243 to .063. On clinical notes it fell from .258 to .185. For binary outcomes on notes, it rose from .30 to 1.34 points. With a large treatment effect in an uncommon two-variable clinical subgroup, binary error **inside that group** under selective treatment increased from 22.62 to 23.57 points using notes. For the independently generated small subgroup on the new tables the corresponding change was 16.76 to 16.77. Neither result supports a change in the default.

The new survival benchmark varies the censoring rule jointly with family and sample size. Within a family, changing sample size also changes the censoring mechanism. We cannot separate those two sources of difficulty from this design.

## Why did the average shift when the true effect was zero?

I reran the two tree regressions from the residual fit on the zero-effect binary studies. Each prediction of treatment probability $\hat e_i$ and response $\hat m_i$ used only factual data in the other two folds. The [diagnostic](../scripts/estimator_lab/projection_diagnosis.py) uses each simulated treatment probability $e_i$ and common arm risk $m_i$ for scoring after estimating the shift.

Write $r_i=A_i-\hat e_i$ and $w_i=1/[\hat e_i(1-\hat e_i)]$. The unbounded constant in the fitted model with no varying effect is

$$
\hat c = \frac{\sum_i w_i r_i(Y_i-\hat m_i)}{\sum_i w_i r_i^2}.
$$

Its numerator has an exact decomposition. The product inside the sum is

$$
r_i(Y_i-\hat m_i)=
(e_i-\hat e_i)(m_i-\hat m_i)
+(A_i-e_i)(m_i-\hat m_i)
+r_i(Y_i-m_i).
$$

The first term measures whether the two errors point in the same or opposite directions for the same patients. Even when the two regressions each have small mean error, the average product of their errors can be substantial. The other two terms describe variation in treatment and response. The components below use the same observed denominator as the fitted constant. Their signed values add in every study. Their root mean squares need not add.

Each row uses six independent populations, scored in binary percentage points. The first two outcome columns show error in the **estimated average effect**. Constant refers to the unbounded fitted constant. The last two columns give the first term and the sum of the two remaining terms in that decomposition.

| Source of confounding | Input | Treatment | Hybrid | Projection | Constant | Shared error | Remaining error |
|---|---|---|---:|---:|---:|---:|---:|
| Curved | table | selected | 1.70 | 2.44 | 2.47 | 2.52 | 1.10 |
| Two conditions | table | selected | 1.26 | 3.72 | 3.73 | 3.16 | 1.93 |
| Many terms | table | selected | 2.26 | 2.39 | 2.44 | 2.61 | 2.34 |
| Three signs | table | selected | .73 | 12.11 | 12.09 | 11.66 | 1.54 |
| Three signs | table | random | .68 | .78 | .78 | .04 | .76 |
| Three signs | rotation | selected | 11.41 | 11.81 | 11.84 | 11.49 | 1.54 |

In the three-sign tables, the two boosted regressions missed the same pattern. Under selective treatment, their errors in treatment probability and marginal response were 21.21 and 17.11 points. In every one of those six studies the product term had the sign of the fitted shift. Its size explains why fitting the intercept again introduced such a large false effect. Under randomization the response regression had the same error of 17.11, but the product term almost vanished. Mixing the inputs also compromised the original hybrid. That is a separate problem from the change in the intercept.

This is a narrow check of a specific residual estimator. The [tests](../tests/test_projection_diagnosis.py) compare its calculations with the original cross-fitting code and verify that either exact regression removes the product term. Across 96 comparisons, the largest difference between the raw constant and the corresponding stored constant after bounding the two arms was .016 points. The full projection also fits patient contrasts, so its average need not match that constant.

I would test future corrections against **both** selective treatment with a known null and selective treatment with real variation in benefit. Matching the marginal predictions in each observed arm alone can leave a coherent, false difference between treatment arms.

~~~bash
d=lab/reader_work/projection
out=lab/reader_work/projection_diagnosis
python -m scripts.estimator_lab.projection_diagnosis "$d" "$out" --indices {0..23}
python -m scripts.estimator_lab.projection_diagnosis "$d" "$out" --report
~~~
