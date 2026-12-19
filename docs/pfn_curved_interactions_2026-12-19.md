# Searching for curved interactions with no marginal effect

December 19, 2026 · Experimental estimator

Suppose the effect of a treatment depends on how far a measurement is from a typical value. It can have the same sign for high and low readings. Now suppose a second measurement reverses that effect. Searching products of two centered measurements can give a score near zero even with a large effect.

For example let $u_1,u_2$ be independent uniforms on $[-1,1]$ and let the treatment difference be proportional to $(u_1^2-1/3)u_2$. Each variable has zero marginal effect. Its covariance with $u_1u_2$ vanishes because $E[(u_1^2-1/3)u_1]=0$. Replacing the first variable with its sign also gives zero. Searching the whole two-variable space spanned by a linear and a quadratic contrast on each input can detect this effect. Correlations between variables and errors in the measurements change these conclusions.

## What the search can use

The [search](../oci/representation_lab/product_spaces.py) computes ranks from context patients, with one additional indicator per variable that is sometimes missing. Each variable contributes a centered rank $u$ and a centered quadratic $v$ orthogonal to $u$. Near-constant directions are suppressed. When a variable has just two possible values its quadratic can add no further information. A group contains every product with one factor per variable in the group. Three variables therefore contribute at most eight directions. Separate representations use just rank products or products of median signs.

Every combination of two and of three distinct variables is considered directly. Each product is scored against the assignment, the outcome after subtracting a mean per arm, and the interaction of these first two signals residualized against them. For a centered, scaled response $r$ and product $f$, use the score

$$
 Z_f(r)=\frac{\sum_i f_i r_i}{\sqrt{\sum_i(f_i-\bar f)^2+.0225n}}.
$$

The sum of squared scores over the group is centered on the approximate number of active directions and scaled by its square root. This is a screening heuristic. Correlation within and across groups can distort the score. Retain the highest 12 groups in each order and representation for each signal, plus groups with strong evidence on both assignment and outcome. Keep all main effects. The [tests](../tests/test_product_spaces.py) compare the blocked search with explicit enumeration.

## Working regression

For a retained group with product vector $\phi$, the two treatment arms can have coefficients $b_0=\alpha-\delta/2$ and $b_1=\alpha+\delta/2$. Include alternatives with only $\alpha$, only $\delta$, or both. Scale the outcome by the within-arm standard deviation pooled across arms. Average over standard deviations .08, .22 and .55 for each active component, rescaled to give a comparable expected squared signal across groups. An association with the assignment can increase prior weight on a common predictor of the response.

For design $X$ centered within each arm, weights $W$ inverse to arm residual variance, and a prior $b=Fz$ for standard Gaussian $z$, let $g=X^TWr$, $H=X^TWX$ for the current outcome residual $r$. Gaussian integration gives

$$
 V=F(I+F^\top H F)^{-1}F^\top,\qquad
 E[b\mid r]=Vg,\qquad
 \log B=\tfrac12 g^\top Vg-\tfrac12\log|I+F^\top H F|.
$$

The [fit](../oci/representation_lab/space_fit.py) uses the full within-group covariance. Each of eight additive components averages these estimates with weights proportional to prior mass times $B$. It cycles through the components three times, working with residuals after subtracting the other components. Unretained candidates contribute neutral evidence and zero prediction. Prior mass accounts for the number of subsets examined at each order.

This approximate procedure uses a working linear model for every endpoint. For restricted time it uses the same cross-fitted, censoring-adjusted response as the reference. Outcome bounding is applied after fitting. Screening uses the same observations as regression. The calculation does not provide exact posterior probabilities or confidence intervals. [Tests](../tests/test_space_fit.py) compare the integration formula with direct Gaussian conditioning and check treatment relabeling, units of the continuous outcome and independence from other query patients.

## Clinical comparison

Before scoring, fix the following comparison on the same 576 factual studies and 22 unsealed cohorts as in the [treatment update analysis](pfn_adjustment_transfer_2026-12-19.md). Test both the combined readers and original documented measurements. Use the external population first. Check all endpoints, arm predictions and grouped calibration, mean and individual effects, spurious variation without effect modification and error by mechanism. Show sensitivity to dropping each population.

1. Compare the two working regressions. The narrower one uses only ranks and signs. The curved one gives 40% of the initial basis mass to the expanded spaces and preserves the same relative weights for the other two bases. It can consider additional supports. The main question is whether it helps on smooth two- and three-factor variation at an acceptable cost in the other settings.
2. Compare each one with the archived hybrid reference. Both the search and the regression model differ.
3. When the paired reference predictions have been rechecked, give each working regression half the weight and the reference half. This tests whether their errors are sufficiently different to make a combination worth studying. The mixing fraction is fixed across outcomes and studies.

The [driver](../scripts/estimator_lab/space_transfer.py) records estimates before calculating the paired scores. It uses the same shuffled prediction rows for all methods. The named comparisons are exploratory given the earlier inspection of these populations.

~~~bash
dest=lab/reader_work/groups
run=(python -m scripts.estimator_lab.space_transfer "$dest")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report "$dest/summary"
"${run[@]}" --frozen "$key" --with-reference lab/reader_work/updates --report "$dest/blends"
~~~

## Results on the external populations

Averaging helped individual treatment-effect prediction when the inputs included all the measured fields. With the features learned from notes and series, the changes were smaller, and the error in the average effect increased. A gain from searching more flexible functions on measured variables does not carry over automatically to a learned embedding.

Each cell lists errors in **CATE / ATE / expected outcome within treatment / grouped arm calibration**, in that order. The two arms contribute equally. Root mean squared errors use percentage points for binary risks, standardized units for continuous outcomes and percentage points of the horizon for restricted time. All methods use the same 192 settings per endpoint.

| Inputs and outcome | Hybrid | Curved | Equal blend |
|---|---|---|---|
| Notes and series, binary | 7.46 / 2.62 / 8.71 / 2.97 | 7.60 / 3.18 / 8.67 / 3.21 | 7.44 / 2.76 / 8.60 / 3.16 |
| Notes and series, continuous | .265 / .081 / .323 / .096 | .270 / .105 / .323 / .105 | .260 / .087 / .317 / .098 |
| Notes and series, restricted time | 7.03 / 2.41 / 8.33 / 2.71 | 7.71 / 2.75 / 8.65 / 3.44 | 7.14 / 2.46 / 8.31 / 2.93 |
| Measured, binary | 7.11 / 2.30 / 7.92 / 3.17 | 6.80 / 2.61 / 6.93 / 3.09 | 6.80 / 2.32 / 7.14 / 3.40 |
| Measured, continuous | .254 / .071 / .285 / .106 | .220 / .071 / .237 / .093 | .221 / .065 / .244 / .098 |
| Measured, restricted time | 6.64 / 2.03 / 7.42 / 2.81 | 6.49 / 2.00 / 6.56 / 2.97 | 6.21 / 1.92 / 6.58 / 2.94 |

Dropping each population in turn, the blend improved on the hybrid for CATE in every omission with the measured fields. With the learned features the blend improved continuous CATE each time but worsened restricted-time CATE each time. It also increased average-effect error for binary and continuous outcomes in every omission.

### Where the extra curvature helped

For a continuous outcome with a smooth two-variable effect and the original fields, the narrow regression recovered 16.8% of the within-study variation, the curved regression 36.3% and the hybrid 14.5%. For smooth three-variable effects those values were 1.9%, −49.9% and 0.2%. Negative values indicate greater centered error than a constant prediction. Each mechanism has just 24 cases, including paired treatment policies. A few extreme predictions can reverse small differences.

The most pronounced instability with learned features occurred in restricted time. Even in zero-effect cases its curved fit predicted root mean squared variation of 4.42% of the horizon, versus 0.37% from the narrow fit and 0.62% from the hybrid. The [follow-up analysis](pfn_followup_weighting_2026-12-19.md) traces part of this failure to the construction of the censored response. These results argue for testing flexible searches alongside simpler fits, with explicit checks for spurious variation and treatment-arm calibration.
