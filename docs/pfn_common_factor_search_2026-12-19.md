# Searching for combinations that affect both treatment choice and prognosis

December 19, 2026 · Development study

**Question.** What if several features together affect both who gets treated and the likely outcome? In the [balancing experiment](pfn_balance_error_2026-12-19.md) the treatment groups looked very similar on the model's selected features. An important three-variable product could still remain imbalanced. Even providing all the measurements did little to remedy the problem.

## Why two separate signals help

For illustration, suppose $H=X_1X_2X_3$ is a product of independent, equally likely signs. Let treatment probability be $.5+cH$ and response $Y=bH+\varepsilon$, with $0<|c|<.5$ and independent centered noise. Treatment has no effect. Each individual sign and pair has the same distribution in both treatment groups, while the true mean response difference between groups is $4bc$. Any weights depending only on one pair leave the group difference unchanged in population. Balancing all the separate pair means does not by itself identify or remove this bias.

Among $n$ patients, both treatment and deviations of the outcome *within the assigned arm* carry information about $H$. Standardizing treatment and the deviations to have variance one, the correlations with $H$ are

$$
2c \quad\text{and}\quad
\frac{b(1-4c^2)}{\sqrt{b^2(1-4c^2)+\operatorname{Var}(\varepsilon)}}.
$$

The residual uses the arm mean rather than a marginal mean. This removes a level shift due to treatment. It also removes some of the association with a confounder. As overlap vanishes the second correlation goes to zero for positive noise variance. A sharp test for treatment assignment is insufficient to estimate a treatment effect there.

## What the estimator can see

The treatment [study](../scripts/estimator_lab/joint_factors.py) repeats the same 576 development conditions, including both random and selected treatment and all three endpoints. It asks about the average treatment effect on the patients in the **context**, rather than transfer to other patients. The separate external cohort does not enter the search. All changes use observed values only.

Fit three folds, stratified by actual assignment, leaving one fold out at a time. Use the original within-training working response for survival and the same held-out correction for censoring throughout. In each training portion standardize treatment and arm-centered responses as in the example. Transform the input columns into two bases, centered ranks and their signs. Treat an absent rank as the middle rank and bound extreme standardized values. Missingness indicators from the original regression remain available. Neither features nor their roles are named.

For every single feature, pair and triple of distinct features in each basis, let $h$ be its product, $h_c$ its centered version and $s$ either of the two standardized response vectors. Calculate

$$
z_s=\frac{h^\top s}{\sqrt{\|h_c\|^2+.01 n}}.
$$

The ridge term limits the advantage of products with little variation. The [search](../oci/representation_lab/common_product.py) evaluates entire blocks by matrix multiplication. It never constructs a patient-by-all-triples matrix. In a local GPU check, the twelve leading products on each criterion matched the results from double precision on examples of 21 and 70 variables. A search of all 1,478,256 triples on 208 measurements and 2,112 patients needed about 81 MB of peak allocated GPU memory for the single-basis check. The [automated tests](../tests/test_joint_balance.py) also compare with direct enumeration in smaller examples.

Retain up to 12 leaders per order and basis using each of two scores. One score is the smaller of the two squared associations. It requires evidence for both. The second is their average. It can detect a combination strongly associated with just one response. All products are eligible regardless of their individual variables' scores. A fixed shortlist still risks missing diffuse confounding. For memory and reproducibility the implementations limit the number of retained products.

## What changes in the four versions?

1. **Pair** reproduces the reference pair-based regressions and balancing criterion. Every run checks the result against the earlier saved scores.
2. **Balance more**, the primary comparison, leaves both regressions unchanged. Give the new products scoring highly on the weaker of the associations additional weight in the balancing objective.
3. **Refit** permits products from either search in the two regressions. The generic balancing criterion can use these additional predictors, as it uses all regression candidates.
4. **Refit more** applies both changes.

For the additional weighting use a smooth score $\operatorname{logistic}(\min(z_A^2,z_Y^2)-\log(9M))$ for the first shortlist. Here $M$ counts all products for that order across both bases. Cap the sum of the weights in each order at one by proportional rescaling, and divide by three. Multiply each new product by the square root of its assigned weight and append it to the original balance features. Under independent standard normal noise scores the weaker squared association has a tail probability bounded by $\exp(-u)$ at threshold $u$ for $u\geq0$. This motivates the scale of the penalty. Real predictors are correlated and our noise scores need not be independent or normal. These weights are heuristic.

The [fold estimates](../oci/representation_lab/joint_balance.py) use the same nonnegative weighting algorithm and conditional working responses as before. Compare average-effect RMSE, error in the two mean outcomes, imbalance and noise components, signed errors aligned with confounding, and loss of effective sample size under random assignment. Report by the order of the common factor as a diagnostic. The common factor itself enters only the scoring stage. These experiments do not change the deployed estimator.

~~~bash
out=lab/reader_work/joint_factors
key=$(python -m scripts.estimator_lab.joint_factors "$out")
python -m scripts.estimator_lab.joint_factors "$out" --frozen "$key" --indices {0..5}
python -m scripts.estimator_lab.joint_factors "$out" --frozen "$key" --report "$out/summary"
~~~
