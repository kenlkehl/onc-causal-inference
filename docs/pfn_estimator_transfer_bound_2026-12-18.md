# How accurate does the learned representation need to be?

**A useful encoder can learn anonymous features.** It matters whether the benefit patterns a study can represent with those features resemble the truth in new patients. Each pattern can depend on one, two or three features. No part of the method needs a feature name.

This calculation gives a sufficient condition in the [same randomized example](pfn_estimator_geometry_2026-12-18.md) where an unknown rotation made prediction extremely difficult. The benefit is either +5 or −5 percentage points. There are 20,000 patients. The question is how much squared effect error one can remove, compared with predicting no benefit for everyone.

A representation trained on **independent** histories offers candidate subgroups defined by the signs of the scores, including all two-way and three-way products. Search every candidate, keep the largest absolute treatment–response association only if it passes a multiplicity cutoff, and use that association as the coefficient. Neither the size of the effect nor the useful coordinates are supplied.

## From representation quality to prediction

Suppose the candidate signs are orthonormal in the patient population. For example, this holds for products of distinct, independent, fair signs. The table gives lower bounds on the expected fraction of squared error removed by the search. The first column is the agreement of the best available pattern with the **sign of benefit**, allowing a flip in its orientation. Only the mathematical analysis gets to know that agreement. The algorithm has to find the pattern from noisy outcomes.

| Best agreement in new patients | Sign correlation | 32 inputs and 5,488 candidates | 500 inputs and 20,833,750 candidates |
|---:|---:|---:|---:|
| 87.5% | 0.75 | 34.2% | 6.1% |
| 90% | 0.80 | 47.8% | 14.3% |
| 92.5% | 0.85 | 60.7% | 26.0% |
| 95% | 0.90 | 72.9% | 41.0% |
| 97.5% | 0.95 | 84.4% | 58.2% |
| 100% | 1.00 | 95.4% | 76.2% |

Figures are rounded down. These numbers describe one specific randomized experiment. The gap between the columns measures the price of searching more hypotheses. It gives a statistical rationale for learning a compact representation before searching.

An adequate representation for prediction of the outcome can still be inadequate for prediction of benefit. If each of three true signs is read independently with error $e$, agreement of the product is $(1+(1-2e)^3)/2$. With a 5% error on each sign, agreement on the triple is only 86.45%. With correlated reading errors this particular formula need not hold. For continuous Gaussian inputs, if three independently learned directions have angles $\theta_j$ from their corresponding directions after sign matching, a union bound gives agreement at least $1-\sum_j\theta_j/\pi$. That statement uses the fact that a pair of halfspaces through the origin disagree on a fraction $\theta_j/\pi$ of directions. It does not require the three errors to be independent.

## Mathematical argument

Fix a learned dictionary $g_1,\ldots,g_M$ of functions taking values in $\{-1,1\}$. It is independent of the patients about to be used to fit the treatment effect. All expectations below refer to that population conditional on the dictionary. The true risk difference is $\delta f$ for a sign function $f$. Treatment is independently randomized with probability one half. Define $H=(2A-1)(2Y-1)$. The binary outcome under treatment $a$ has probability $1/2+(a-1/2)\delta f$. Hence $E(H\mid f)=\delta f$.

Let $r_j=E(fg_j)$. The dictionary can use information available to the predictor even if $f$ depends on unobserved facts. Suppose some index $*$ satisfies $|r_*|\ge r_0$. Flip its sign in the analysis so $r_*\ge r_0$. Let $\mu$ bound the absolute off-diagonal entries of the population Gram matrix $E(gg^\top)$, and $L$ bound its largest eigenvalue. For orthonormal candidates take $\mu=0,L=1$. The following bounds also allow correlated dictionaries.

$$
 \sum_{j\ne *}r_j^2\le L-r_0^2,\qquad
 |r_j|\le 1-r_0+\mu\quad(j\ne *).
$$

For the first inequality, $\|E(fg)\|^2=\sup_{\|v\|=1} E(f\,v^\top g)^2$ where the expectation is squared. Cauchy–Schwarz bounds this by $\sup_v E[(v^\top g)^2]\le L$. For the second, write $f=g_*+(f-g_*)$ and use $E|f-g_*|=1-r_*$. The bounds apply even if several candidates approximate the true rule.

For each $j$ let $K_j=(n+\sum_i H_i g_j(X_i))/2$. Marginally $K_j\sim\mathrm{Bin}(n,(1+\delta r_j)/2)$. Pick the largest absolute $S_j=(2K_j-n)/n$ if it passes the cutoff $T_j=\{\max(K_j,n-K_j)\ge k\}$. Choose $k$ as one plus the upper binomial quantile at tail probability $.01/(2M)$ under a fair coin. The [implemented search](../oci/estimator_lab/signs.py) predicts $S_j g_j$ if selected, zero otherwise. Correlations among these scores can be arbitrary.

For a selected $j$ the gain is $2r_j S_j/\delta-(S_j/\delta)^2$. If only candidate $*$ were considered, the expected gain would be bounded below by

$$
 r_0^2 P_{r_0}(T)-1/(n\delta^2).
$$

Indeed completing the square gives $r_*^2-(S_*/\delta-r_*)^2$. The unconditional variance of $S_*/\delta$ is at most $1/(n\delta^2)$. The two-sided passing probability increases with absolute correlation. To see this, the derivative of a binomial upper tail at $k>n/2$ with respect to $p$ is $nP\{\mathrm{Bin}(n-1,p)=k-1\}$. Subtract the derivative for the reflected tail. For $p\ge1/2$ the former probability is at least the reflected one.

Whenever a competing candidate passes, conservatively charge one unit for the possible loss of the preferred estimate and an additional $U_j^2+2|r_j|U_j$ for the potential cost of using the competitor, where $U_j=|S_j|/\delta$. This overcharges when more than one competitor passes or the preferred estimate still wins. Define

$$
 h(t)=E_t[\mathbf1_T(1+U^2+2tU)].
$$

This is nondecreasing for $t\ge0$ by the same binomial tail argument. If $h(t)\le A+B t^2$ for $0\le t\le\min(1,1-r_0+\mu,\sqrt{L-r_0^2})$, with $B\ge0$, then

$$
 G\ge r_0^2 P_{r_0}(T)-1/(n\delta^2)-(M-1)A-B(L-r_0^2).
$$

The [calculation](../scripts/estimator_lab/transfer_bound.py) divides the interval into 4,096 pieces. It puts the value of $h$ at the right endpoint below the quadratic at the left endpoint of each piece, using several choices of $A$ and taking the best valid bound. This covers the entire interval. Binomial tail moments are computed in double precision using the first two factorial moments. A negative value supplies no useful guarantee. We do not replace it with a claim that the search must help.

For example, at $r_0=0.85$ with 32 inputs, weakening the geometric assumptions to $\mu\le0.05,L\le5$ still gives a gain of at least 53.5%. A large group of nearly interchangeable candidates can make this argument uninformative.

## What this says about clinical data

The result gives one concrete reason to care about extracting the right features from the history. It does not supply the true $r_0$ for any patient population. The support requirement, randomization, sign structure, independence of pretraining from the clinical sample, and fixed probability scale all matter. For example, the [experimental temporal reader](pfn_estimator_temporal_2026-12-18.md) can be fitted to the same patients used for outcome regression. That setting requires separate evaluation because the independent-dictionary condition above may fail. The larger observational model also has to adjust for treatment choice and estimate two outcome levels.

Reproduce the table with `python -m scripts.estimator_lab.transfer_bound lab/transfer_bound.csv` in a new output location. No patient data enter the calculation.
