# How many measurements act together in a synthetic treatment effect?

December 20, 2026 · Structural audit of the [evaluation equations](../scripts/estimator_lab/reader_trials.py)

Three different properties matter. A response equation might use three inputs in a single term. The treatment benefit could still be predictable from one input alone. And applying a nonlinear function to a **sum** of simple terms can create a truly higher-order relationship. This audit separates those possibilities without estimating any treatment effects from observed outcomes.

The quantity of interest is the difference between the two true conditional means, on the scale of probability, the continuous response or restricted survival time. We also report the two means separately. A model can face a difficult prognostic problem even in a study with a constant treatment difference. For example, shifting the log odds by the same amount for everyone gives different absolute benefits at different baseline risks.

## Two reference populations

The [audit](../scripts/estimator_lab/interaction_degree.py) uses a fixed equation at a time. It holds fixed all decisions the simulator makes using its context. These include the clinical measurements used, cutoffs, centering and treatment magnitude. It evaluates the function at artificial combinations of the context measurements. The code checks that these extra combinations cannot change the earlier treatment rule or the original patients' outcomes under either arm. It runs without predictive models, individual prediction files or fitted scores.

1. **Clinical domains.** Draw the common characteristics, history summaries and cancer-specific variables independently. Sample all variables of a domain from the same person. This preserves associations within a domain. In the single, subgroup, pair, triple, hierarchy and boundary equations the treatment effect uses at most one input from each domain. This makes it possible to ask, for example, what fraction of the variance of a nominal triple genuinely needs all three inputs.
2. **Individual fields.** Draw each of the 78 recorded variables independently from its empirical marginal distribution. Assign a new random color to each field, independently and uniformly among four colors. A four-color interaction requires dependence on at least four separate fields. It can reveal a higher-order dependence even when no individual term in the original equation contains four variables.

These are mathematical reference distributions. Recombining variables can produce states that are rare or impossible in actual patients. A derived field such as a score counts as a single recorded input. Using the original measurement scale, raw variables that define a derived score, or a correlated reference population could change the answer.

## How the calculation works

Under a product distribution any square-integrable function can be decomposed into a constant and mutually orthogonal components indexed by subsets of the independent inputs. A component has mean zero if we integrate over even one of its inputs, keeping the others fixed. Its variance is the contribution that requires that whole subset.

Take two independent samples of each group of inputs. Calculate the response at all eight or sixteen combinations formed by choosing the first or second sample of each group. If two combinations share exactly the groups in $S$, their covariance is the sum of variances of all nonconstant components supported on $S$. Every other term has at least one independent, centered factor and drops out. Subtract contributions for smaller subsets to get the part that requires all groups in $S$. With $d$ groups the highest-order contribution also has a direct expression

$$
V_{1,\ldots,d}
=2^{-d}\, E\!\left[
  \left(\sum_{b\in\{0,1\}^d}(-1)^{\sum b_j} f(X_b)\right)^2
\right].
$$

Every term missing one or more of the $d$ groups cancels exactly. For a term using all groups the squared contrast leaves $2^d$ equal contributions in expectation.

In the coloring experiment, a component of order $k$ survives this test if all four colors occur among its $k$ fields. Its probability of surviving is

$$
p_k=1-4(3/4)^k+6(1/2)^k-4(1/4)^k,\quad k\ge 1.
$$

It is zero through order three, $3/32$ at order four and increases toward one. Let $q$ be the fraction of variance that survives, averaged over colors. The fraction $H$ attributable to terms of order at least four must satisfy

$$
q \le H \le \min(1,32q/3).
$$

These are bounds on population quantities for the independent-field reference. The numerical estimates have Monte Carlo error. The limits describe algebraic identifiability under the reference distribution. We estimate an upper limit separately for each equation and average the limits. The fraction is undefined for a constant difference, so zero and constant effects contribute only arm results.

## Checks

The [tests](../tests/test_interaction_degree.py) exhaustively enumerate a mixture of first-, second- and third-order terms and all 256 colorings of a pure four-way product. They also show how clipping an additive function can introduce a four-way interaction. The numerical audit fails if it detects four-way dependence beyond numerical tolerance for any treatment equation declared to use at most three fields.

~~~bash
python -m scripts.estimator_lab.interaction_degree lab/reader_work/degree --draws 4096
~~~

## Findings

In the kidney and melanoma cohorts, **most variation in the three-factor product truly required all three domains**. A smooth boundary using one measurement from each domain looked much simpler. Single-variable information accounted for two thirds of its variation.

The entries below are mean shares of variation under independent draws of the three domains. Each row covers eight equations, four per cancer. The three endpoints change the size and location of the effect while preserving these shares for the six rows shown. Treating the three endpoints as independent replications here would triple the apparent amount of evidence.

| Equation | Single-domain terms | Two-domain terms | Three-domain terms |
|---|---:|---:|---:|
| Single finding | 100% | 0% | 0% |
| Subgroup defined by two measurements | 60.8% | 39.2% | 0% |
| Pair product | 0.6% | 99.4% | 0% |
| Three-factor product | 1.1% | 12.6% | 86.3% |
| Smooth boundary | 67.6% | 31.5% | 0.9% |
| Single plus pair plus triple | 34.0% | 23.3% | 42.7% |

The simulation used 4,096 pairs of independent draws for each equation. The estimated Monte Carlo standard error for the 86.3% entry was 2.0 percentage points and for the 0.9% entry was 0.03 points. Individual estimates can cross zero or 100% due to sampling. They were left untruncated. Standard errors here describe the numerical calculation with these eight equations fixed. Performance on a different set of equations may differ substantially.

### Can more than three recorded fields act together?

In the independent-field experiment, the estimated contribution requiring all four colors was below $10^{-28}$ of effect variation in every row of the first table after averaging across equations. There were two exceptions to a three-field maximum elsewhere in the study.

| Equation | Endpoint | Lower estimate of order ≥4 | Upper estimate | Monte Carlo SE of lower estimate |
|---|---|---:|---:|---:|
| Clipped sum of six terms | All three | 0.10% | 1.06% | 0.007 points |
| Constant odds ratio | Binary | 1.11% | 11.81% | 0.093 points |
| Constant positive mean ratio | Continuous | 0.15% | 1.63% | 0.013 points |
| Constant odds ratio of the horizon-normalized mean | RMST | 1.09% | 11.63% | 0.125 points |

Clipping the combined signal induces some higher-order dependence even when the individual products have at most three inputs. A common odds ratio acts through the full prognostic function when translated into absolute benefit. This dependence persists without a single modifier of the log odds ratio. The normalized RMST construction is a mathematical transformation of expected restricted time, unrelated to an assumption of proportional hazards.

Across the ten laws, estimated upper bounds for interactions of four or more fields in the **arm means** averaged 1.7% and 1.6% for binary outcomes, 0.48% and 0.49% for continuous outcomes and 1.9% and 1.8% for RMST. These averages can hide more difficult individual equations.

The cleanest test of a three-way benefit interaction is the product row. Keep the linked and clipped equations as separate stress tests. The presence of higher-order terms in these other settings cannot explain a failure to estimate the dedicated three-way product.

The [aggregate results](pfn_reader_evidence_2026-12-20.zip) include all three populations as a sensitivity analysis and separate arm summaries under both references. Including ovarian cancer changed the lower estimate for the linked binary outcome from 1.11% to 1.09%. It changed the RMST estimate from 1.09% to 0.80%.
