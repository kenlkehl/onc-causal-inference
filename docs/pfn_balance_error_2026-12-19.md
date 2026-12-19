# How much of the average treatment error comes from confounding?

December 19, 2026 · Exploratory analysis plan for synthetic studies

An observational study can give the wrong average effect for at least two reasons. Treated and untreated patients can differ systematically in their expected outcomes. Even perfectly balanced groups can give different results by chance. We can distinguish these sources in a simulator, which permits an unusually direct test of how well a learned representation supports adjustment.

This study reuses the [cohort transfer experiment](pfn_cohort_transfer_results_2026-12-19.md). It estimates the effect in the **context patients themselves**. This removes a third problem, a shift in the population where the predictions will be applied. The context patients have one treatment and one factual response each. We never use the external cohort to choose any weights. The six cancer families, 96 simulated mechanisms, two assignment policies and three outcomes are fixed. Compare the combined learned text and dated measurements with the full 70-column table as a reference for how much is lost when reading medical records.

## Estimators

For each arm use three stratified folds. In two folds fit an arm regression and a treatment probability model, using only measured inputs, treatment and observed outcome. Selection considers main effects, nonlinear transforms, missingness and pairs. These are the preliminary fits of the [study estimator](../oci/estimator_lab/adjustment.py). For restricted survival times use the same folds as the [conditional survival and censoring adjustment](../oci/estimator_lab/censor.py). The response used for residual correction is its observed-data estimate of restricted time. The preliminary arm regression uses a simpler within-arm working response derived inside its own training portion.

On the remaining fold, denote the fitted outcome for this arm by $m_i$, the indicator of this arm by $T_i$, and the held-fold size by $n$. Use

$$
\widehat M=\frac{1}{n}\sum_i m_i+\sum_{T_i=1} w_i(Y_i-m_i).
$$

Average estimates across folds in proportion to fold size. Compare the raw arm mean, the fitted mean with no adjustment, equal weights, normalized inverse probabilities clipped at .035 and .965 before inversion, and two ways to calibrate the weights. The raw comparison uses the same underlying responses and calculates means over the entire arm. All calculations use [factual observations](../oci/representation_lab/balancing.py).

## Choosing how closely the groups should match

Consider features $F_i$ of a held patient. Write $b=\operatorname{mean}_i F_i$. The **balance** condition solves

$$
\min_{w\ge0,\ \sum w_i=1}\ \sum_{T_i=1}w_i^2 + R^2\left\|\sum_{T_i=1} w_i F_i-b\right\|^2,\qquad R=0.5.
$$

This is a version of [approximate residual balancing](https://arxiv.org/abs/1604.07125) with a quadratic imbalance penalty, closely related to [augmented minimax linear estimation](https://arxiv.org/abs/1712.00038). The variant called **tilt** uses squared distance from the normalized inverse-probability weights for the first term. It has a different objective.

Here is the reason to try the first objective. Condition on the training folds, held-fold measurements and assignments. Assume the held outcomes are conditionally independent with the desired arm means and variances at most $\sigma^2$. Suppose the remaining regression error is $c+F_i^\top\beta$ with $\|\beta\|\le R\sigma$. The constant cancels. By Cauchy–Schwarz, worst-case squared bias is bounded by the second term times $\sigma^2$, and the first term times $\sigma^2$ bounds variance. This is a conditional calculation for one fold. It gives no guarantee that a true confounder is represented, the error lies in this class, or censoring was addressed correctly. The folds share training observations.

Use held-fold standardized predicted arm means and treatment probability with 40% of the feature norm budget. Use 30% equally over the library of terms and 30% proportional to evidence that the term predicts both treatment and prognosis in the two training folds. That evidence is the squared minimum of the absolute treatment score and the larger absolute within-arm response score, capped at 144. Constant directions can have zero contribution. The choices of scale and regularization are working assumptions.

We solve the dual problem. For $m$ observations in the arm, write $z=m w$, $x_i=R\sqrt{m}(F_i-b)$ and let $q$ be the reference weights scaled to mean one. The dual criterion for vector $u$ is

$$
\frac12 \|u\|^2+\max_{z\ge0,\ \bar z=1}\left\{\frac{z^\top x u}{m}-\frac{\|z-q\|^2}{2m}\right\}.
$$

Minimize this function over $u$. The maximizer is the Euclidean projection of $q+xu$ onto the scaled simplex. Differentiating the minimized objective with respect to $u$ gives the optimality check $u+x^\top z/m=0$. The [tests](../tests/test_balancing.py) compare this solver with direct constrained optimization and check that changing a held patient's outcome does not change the fitted features or assignments used to calculate weights.

## Exact decomposition for scoring

The [scorer](../scripts/estimator_lab/balance_study.py) obtains the two true mean outcomes for each patient **after** computing all estimators. It checks that regenerating the same simulation to obtain these quantities left the observed sample identical. Each arm error separates into

$$
B=\overline{m-\mu}+\sum_{T_i=1}w_i(\mu_i-m_i),\qquad
N=\sum_{T_i=1}w_i(Y_i-\mu_i).
$$

Take differences between arms for both parts and average over the folds. The observed ATE error is exactly $B+N$. For a direct regression set the residual weights to zero. For the raw comparison set the fitted means to zero. $B$ includes remaining imbalance and regression error even under randomization. For RMST, $N$ also includes error from handling censoring. The two components are correlated across folds, so report their cross term. Their squared values alone do not partition the error.

Compare assignment by the study's treatment rule with randomization for the same response surfaces. Align the sign of the errors with the direction of the shared term in the treatment and prognosis equations to detect bias that cancels in an ordinary average. Other correlated factors may also contribute. Separately check cases where that shared term uses one, two or three variables. The primary weight comparison uses balance versus inverse probability. The question for any subsequent modification of the patient model is whether the improvement justifies testing it on **new study designs**. This diagnostic does not change any patient prediction.

~~~bash
dest=lab/reader_work/balance
id=$(python -m scripts.estimator_lab.balance_study "$dest")
python -m scripts.estimator_lab.balance_study "$dest" --frozen "$id" --indices {0..5}
python -m scripts.estimator_lab.balance_study "$dest" --frozen "$id" --report "$dest/summary"
~~~
