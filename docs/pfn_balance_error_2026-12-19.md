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

## Results

The balancing method reduced its own measure of imbalance. For binary outcomes with both readers, the weighted distance to the target covariates fell from .046 to .026. The effective sample fractions remained near 96%. ATE error under selected treatment fell by just .036 percentage points. The difference was small but in the favorable direction after leaving out any cancer. Under random treatment there was little left to correct. The extra variability raised error slightly.

Each entry below is ATE RMSE across 96 designs. The population is the **context patients**. Binary and RMST errors are percentage points, continuous errors are in units of outcome noise. Both readers means the larger text and time series readers. The structured comparison supplies all 70 measurements, with no variable roles.

| Endpoint | Representation | Assignment | Raw | Regression | Inverse | Balance | Tilt |
|---|---|---|---:|---:|---:|---:|---:|
| Binary | Both | Selected | 5.30 | 4.05 | 4.16 | 4.13 | 4.13 |
| | All 70 | Selected | 5.30 | 3.87 | 4.01 | 3.92 | 3.93 |
| Continuous | Both | Selected | .223 | .153 | .159 | .157 | .157 |
| | All 70 | Selected | .223 | .144 | .151 | .148 | .148 |
| RMST | Both | Selected | 5.09 | 3.73 | 3.87 | 3.81 | 3.79 |
| | All 70 | Selected | 5.13 | 3.55 | 3.79 | 3.72 | 3.71 |

The raw RMST calculation uses a working response corrected for follow-up. Its dependence on available measurements explains why the first column can change between readers. With random assignment, the inverse and balance errors for both readers were 2.16 and 2.19 for binary, .051 and .053 for continuous, and 1.75 and 1.75 for RMST.

### Which measurement was missing from the balancing target?

In these fits the preliminary regressions and weight features used single variables and pairs. We grouped studies by the number of variables acting **together on treatment choice and prognosis**, independently of what made benefit vary. With three, large systematic errors persisted even giving the estimator every variable. The model could balance its selected features and entirely miss an important product.

| Endpoint | Common factor size | Designs | ATE error, both | ATE error, all 70 | Imbalance component, both | Imbalance component, all 70 |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 1 | 25 | 2.89 | 2.78 | 1.51 | .80 |
| | 2 | 37 | 3.78 | 3.29 | 2.35 | 1.75 |
| | 3 | 34 | 5.14 | 5.09 | 5.06 | 5.07 |
| Continuous | 1 | 25 | .075 | .053 | .062 | .032 |
| | 2 | 37 | .108 | .080 | .090 | .060 |
| | 3 | 34 | .230 | .230 | .211 | .211 |
| RMST | 1 | 25 | 2.15 | 1.98 | 1.46 | .77 |
| | 2 | 37 | 2.58 | 2.09 | 2.29 | 1.77 |
| | 3 | 34 | 5.51 | 5.61 | 5.05 | 5.06 |

The last two columns give the root mean square of the residual imbalance term in the decomposition. For the three-variable binary case with both readers the noise component was 2.27 points. The imbalance component averaged +3.42 points when oriented in the expected confounding direction. In the 96 randomized binary cases overall its oriented mean was −.02 points. The shared factor's sign is available only to the evaluator.

This reveals a limitation of the **pair-based adjustment experiment**. The reference hybrid also searches some triples and uses additional regressions. On the original external query patients with three-variable common causes, the hybrid's selected-treatment binary ATE error was 3.67 with both readers and 2.72 with all measurements. Those are different target patients. A fair treatment estimator comparison needs the same query population and support conditions, with no mechanisms available to any fitting step.
