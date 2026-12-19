# Does making interactions easier to fit in historical trials help in a new study?

December 19, 2026 · Development experiment

**Only a small improvement carried over to the historical prediction check. It did not carry over consistently to the clinical prediction measures.** I would keep the simpler way of organizing the reader's features.

## Motivation

Suppose that a two-variable interaction depends on a product of two clinical traits. A text reader distributes both across many features. If those traits reappear in different historical studies, it might be possible to collect each one into a single feature. Then the new study could learn a single coefficient for that product. An [earlier experiment](pfn_interaction_coordinates_2026-12-19.md) used second moments and orthogonal rotations. Here we allow correlated features and optimize a prediction loss directly.

## What was trained

The [implementation](../oci/representation_lab/predictive_dictionary.py) takes the same synthetic historical patients and two versions of the features. The first uses the neural text reader. The second also uses the neural reader for dated measurements. Neither reader's weights change. The historical trials supply observed treatment and response. For each patient and trial we use the centered factual outcome and its product with the randomized treatment sign. Their conditional means are proportional to the average level and the treatment difference, respectively.

We remove site means, whiten the reader features $Z$, and fit 80 directions $D$ using a sparse decomposition of their associations with these responses. This is the starting point for both refinements. In each let $F$ include $ZD$. In the product refinement it also includes all 3,240 possible products, including squares. Remove the within-site mean of each term and scale by the training standard deviation with floor 0.05. For each response $y_j$ fit sparse coefficients $b_j$ minimizing

$$
\frac{\|y_j-F b_j\|^2}{2n}+\lambda\left(\|b_{j,\mathrm{linear}}\|_1+1.25\|b_{j,\mathrm{product}}\|_1\right).
$$

For the additive refinement omit the products. We use 2,048 trials and 72,203 training patients, $\lambda=0.034$, and 24 updates to $D$. Each update takes the derivative of the average loss through the product and standardization operations, holding the fitted coefficients fixed. Normalize each direction to unit length after a bounded step in the tangent plane. This derivative agrees with the derivative of the optimized value at a regular, unique exact inner solution. Small optimization errors can still change which terms have nonzero coefficients. The [tests](../tests/test_predictive_dictionary.py) check gradients against automatic differentiation and the sparse solver against numerical references.

### Historical check

Reserve the other 1,024 simulated trials. For each of three disjoint 4,096-patient subsets of the historical training people, fit coefficients using main effects and products with $\lambda=0.05$. Assess predictions on the same 8,494 historical validation people. Remove site means separately for this check. The metric is the reduction in squared error from a centered zero prediction, $2E[y\hat y]-E[\hat y^2]$, in training-standardized units. The patients in the small fitting subsets have contributed to learning the directions. These are new trial assignments, with patient reuse across trials. The check does not simulate confounding.

| Reader | Refinement | Factual outcome | Signed outcome |
|---|---|---:|---:|
| Text | Starting point | 0.16440 | 0.01304 |
| Text | Additive | 0.16564 | 0.01307 |
| Text | Products | 0.16611 | 0.01316 |
| Text and dated measurements | Starting point | 0.20875 | 0.01687 |
| Text and dated measurements | Additive | 0.21028 | 0.01692 |
| Text and dated measurements | Products | 0.21125 | 0.01705 |

The largest residual in the proximal optimality check across these small-study regressions was 0.0024. The training fits used a tolerance of 0.0001 with a cap on polishing iterations. Treat the small historical differences as exploratory.

## Transfer to treatment prediction

Each of these six projections supplies 80 features plus the same 64 local text features to the frozen hybrid estimator. The same 4,096 context and 512 query patients per cancer were used in every comparison. There are 30 study conditions per endpoint across six cancer populations, with five mechanisms per population. The entries are RMSE for **individual treatment benefit / average benefit / predicted arm outcomes**. Binary and RMST use percentage points of risk and of the horizon. Continuous uses units of outcome noise.

| Reader | Refinement | Binary | Continuous | RMST |
|---|---|---:|---:|---:|
| Text | Starting point | 6.84 / 2.02 / 10.14 | .219 / .065 / .457 | 7.48 / 1.66 / 9.01 |
| Text | Additive | 6.75 / 2.00 / 10.24 | .226 / .067 / .465 | 7.62 / 1.69 / 9.17 |
| Text | Products | 6.85 / 2.05 / 10.10 | .224 / .066 / .459 | 7.51 / 1.71 / 9.03 |
| Text and dated measurements | Starting point | 6.87 / 2.03 / 9.86 | .226 / .065 / .436 | 7.52 / 1.67 / 8.75 |
| Text and dated measurements | Additive | 7.14 / 2.07 / 10.33 | .236 / .068 / .438 | 7.74 / 1.71 / 9.05 |
| Text and dated measurements | Products | 7.09 / 2.07 / 10.24 | .233 / .067 / .435 | 7.64 / 1.74 / 8.96 |

The historical check puts most of the weight on prognosis. The downstream estimator uses different regularization, a different interaction search and a new distribution of patients and study mechanisms. Improving one surrogate cannot justify replacing the reader. The starting points in this table used a different panel of historical trials from the originally selected reader, so differences relative to that earlier reader also reflect the choice of panel.

## Reproduction

Use the [preprocessed historical trials](pfn_interaction_coordinates_2026-12-19.md). The [fitting driver](../scripts/estimator_lab/predictive_dictionary.py) stores the full optimization path, validation scores and frozen projection. A separate scoring driver assesses predicted treatment effects and both arms.

~~~bash
work=lab/reader_work
for mode in text joined; do
    dest="$work/pred2_$mode"
    python -m scripts.estimator_lab.predictive_dictionary "$dest" "$mode"
    python -m scripts.estimator_lab.reader_panel "$work/fitted" {0..5} \
      --paths "$dest/values/develop" "$work/recorded/develop" \
      --views view_${mode}_{start,additive,products}+view_local
done
python -m scripts.estimator_lab.reader_panel "$work/fitted" {0..5} \
  --views view_{text,joined}_{start,additive,products}+view_local \
  --report "$work/fitted/summary"
~~~
