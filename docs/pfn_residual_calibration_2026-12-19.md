# Can we train directly against predictable errors?

December 19, 2026 · Exploratory treatment estimator experiment

A prediction can have a small average error and systematically overstate the difference between high-risk and low-risk patients. The same problem can occur in treatment benefit. We can test for these patterns in simulated historical trials using **one randomized, observed outcome per person**. Neither the equation that produced the observations nor any counterfactual is given to the learner.

The [existing model](pfn_estimator_training_2026-12-18.md) combines 14 ways to estimate outcomes in a study. Its network receives summaries of the context, including the amount of treatment imbalance and how much the predictors disagree. It learns different combinations for the average outcome, individual departures from that average, the average treatment difference and individual departures from that difference. We keep the same 22,519 training and tuning studies, partitions, fits, candidate models, initializations and stopping rules. We change the criterion used to select the weights.

## An observable training loss

Fix a study and a group of additional patients for training the combination rule. Let $F$ be the matrix of candidate predictions on those patients. Each prediction was fitted to a separate context. Let $w$ be the combination weights and $p=Fw$. The argument applies separately to the two treatment arms' midpoint and to their difference. Write $Z$ for the [randomized response signal](pfn_estimator_training_2026-12-18.md), with conditional expectation equal to the target $d$. The vector $Z$ can be very noisy.

Suppose $f$ is one of the candidate columns. Center it on the additional patients to get $h$. Consider a term measuring whether predicted differences between patients align with the errors of the combination,

$$
L_f(w)=\frac{\left[\operatorname{mean}\{h(p-d)\}\right]^2}
                  {\operatorname{mean}(h^2)+0.03^2}.
$$

Use the original training units. The denominator reduces the influence of small fluctuations in nearly constant predictions. For a single column the term is bounded by the squared error of the centered prediction, by Cauchy–Schwarz. It penalizes errors along an interpretable direction that another predictor could recognize. It does not ensure calibration within subgroups or at every predicted value. The arm midpoint and treatment difference can be correlated, and the two fits do not test each other's directions. We therefore evaluate calibration for each treatment separately.

Replacing $d$ with $Z$ inside the square adds a variance term in expectation. That term is independent of $w$, since the directions and their scales came from the context and covariates alone. For **fixed** candidate weights, differences between objectives are unbiased conditional on the context and the held covariates. This is not true of a report on the same observations after fitting. Early stopping uses a separate set of studies.

### Calculation from stored statistics

Write $C$ for the covariance matrix of the 14 varying predictions, and $b$ for their covariances with $Z$. Center on the randomized sample even though the predictions have already been centered on a context sample. Let $D$ be diagonal with entries $1/[14(C_{jj}+0.03^2)]$. Add the mean penalty over candidates to the existing individual loss for each of the two targets. The added loss up to a constant is

$$
w^\top C D Cw-2 w^\top C D b .
$$

The columns that supply average levels drop out. The change can be made [directly to the stored moments](../oci/representation_lab/calibration.py), so it requires no new engine fits. The [tests](../tests/test_factual_projections.py) enumerate all 32 treatment assignments of five patients. Their expected loss differences agree with calculating the objective from known means. This is a software test only.

## Matched comparisons

* **Reference** uses the established four loss terms and prediction settings.
* **Directions** adds the mean projected residual criterion at unit strength, the primary comparison.
* **Variation** instead doubles the contribution of centered patient differences in the original loss. This tests whether a general emphasis on individual prediction has similar consequences. Its added term is at least as large in the full-data calculation.

Use the same post-fitting adjustment for weak evidence of binary effect variation in all three. Record CATE, ATE, error in each arm, binned calibration, calibration slopes and predicted variation on null studies. Use the unsealed development collections for difficult structured and embedded inputs, synthetic clinical histories, trajectories, cancellation, the binary sample-size study and the 500-dimensional study. The context fits are identical and can be reused, with file checks for model order and observations. The studies are grouped by design and endpoint. They provide development comparisons, not independent replicates of real-world treatment decisions.

The primary clinical reader comparison on [reserved patients](pfn_reserved_histories_2026-12-19.md) keeps its estimator fixed regardless of these results. A change to the combination rule requires a separate prospective assessment. Our criterion would favor better arm calibration with comparable or lower CATE, ATE and arm errors, and no increase in false variation on constant-effect cases. We assess the final predictions on their natural scales, including any clipping at the bounds. The training loss uses the linear combination before clipping.

~~~bash
dest=lab/reader_work/calibration
for loss in directions variation; do
    python -m scripts.estimator_lab.fit lab/broad "$dest/$loss.npz" \
      --broad --count 16384 --limited-root lab/support --limited-count 6144 \
      --supported-only --projection "$loss"
done
~~~

The [scoring program](../scripts/estimator_lab/projection_check.py) checks that the reference model is unchanged and the two losses used the same training studies and feature normalization. It applies the same overlap and weak-evidence adjustment to both fits, using the reference settings. Run it after preparing the seven prediction collections with the existing [per-study estimator](../scripts/estimator_lab/banks.py).

~~~bash
python -m scripts.estimator_lab.projection_check "$dest" --report "$dest/summary"
~~~
