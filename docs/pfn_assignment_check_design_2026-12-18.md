# Supplemental check on confounding by a pair

December 18, 2026 · Planned before scoring the new fits · [Main comparison](pfn_estimator_comparison_design_2026-12-18.md)

The nuisance regression considers products of at most the top 20 marginal variables. The subsequent treatment-effect regression has access to other pairs. A common cause such as the parity of two independent bits can evade the first screen. If each of 500 features were equally likely to enter the top 20 independently of the joint signal, only 190 of the 124,750 possible pairs would be covered. The actual screen is data dependent, so measure inclusion directly.

This is a separate falsification test of one proposed explanation for residual confounding. It does not enter training, change any predeclared comparison cases, or select a model.

## Discovery

Screen all pairs of context columns with both 0 and 1 and no other observed values. Use the observed context assignment and covariates alone. For each pair with at least 16 complete observations in each cell, compute

$$
D=(\bar A_{00}-\bar A_{01}-\bar A_{10}+\bar A_{11})/4.
$$

Take the largest absolute $D$ relative to its bound. Require $|D| > \sqrt{\log(2M/.01)\,\sum_{b,c} 1/n_{bc} / 32}$ with $M=P(P-1)/2$, including any nonbinary columns in this count. This is the two-sided Hoeffding bound with a union bound over pairs, conditional on covariates and independent treatment draws, for a zero expected factorial contrast in the observed cells. Conditional mean differences induced by other features can also cross this threshold. The test cannot determine the causal role of a feature.

Run this scan on the 216 fresh clean controls, 216 structural cases and 576 fresh incomplete-record cases. Count discoveries in each family. For the structural design only, recover the generating product separately after selection to check identification. On structural cases with a discovery, compare the three unmodified v5 adaptation fits with their weights held fixed under three input choices.

1. Unmodified table.
2. Append the binary indicator that the discovered bits agree. Keep missing values when a bit is missing.
3. Append the same column shuffled independently within context and query using a fixed seed. This controls for width and a new input with the same marginal distribution.

Measure average bias, false patient variation, CATE and arm RMSE, nuisance pair coverage, and regression gates. A false constant treatment effect on the confounded null should diminish when the relationship is visible to the nuisance regression. A purely treatment-predictive instrument gives a separate negative control. Report paired uncertainty over base populations.

As a simple reference for these clean structural cases, standardize observed arm means within the discovered two groups to the query distribution. Use restricted Kaplan–Meier areas for censored outcomes. This reference relies on the deliberately simple assignment mechanism and independent censoring within groups in these cases. It is unsuitable as a general adjustment rule. No mechanism, outcome or oracle information enters the selection step.
