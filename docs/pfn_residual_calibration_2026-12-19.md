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

## Did it change the estimates?

The three fits all scored 4,392 development conditions. All supported estimation. Several use different representations of the same people. Giving each collection equal weight within an endpoint limits the contribution of a large set of repeated conditions. With seven collections for binary and four each for continuous and RMST, we get the following RMSE values. Calibration is the error between predicted and true means grouped by the predictions in each arm.

| Outcome | Loss | CATE | ATE | Arm 0 | Arm 1 | Calibration 0 | Calibration 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Reference | 6.245 | 2.958 | 6.541 | 6.756 | 2.887 | 2.908 |
| | Directions | 6.249 | 2.950 | 6.543 | 6.753 | 2.889 | 2.898 |
| | Variation | 6.237 | 2.972 | 6.541 | 6.752 | 2.889 | 2.903 |
| Continuous | Reference | .3016 | .1590 | .3509 | .3591 | .1265 | .1236 |
| | Directions | .3011 | .1599 | .3510 | .3590 | .1263 | .1233 |
| | Variation | .3031 | .1616 | .3514 | .3595 | .1275 | .1244 |
| RMST | Reference | 6.042 | 3.099 | 6.148 | 6.729 | 2.672 | 2.963 |
| | Directions | 6.013 | 3.064 | 6.145 | 6.716 | 2.650 | 2.922 |
| | Variation | 6.039 | 3.104 | 6.144 | 6.722 | 2.658 | 2.952 |

Binary uses percentage points of risk, continuous uses standard deviations of the outcome noise and RMST uses percentage points of the time horizon. Extra digits show the small scale of the changes. The simulation does not determine their clinical importance.

**The effect was small.** The new projected loss lowered CATE error and calibration error in both arms across each of the four RMST collections. The largest fall in CATE error among those four was .054 percentage points. Average error rose in one. Results for the other endpoints were mixed. For example, in the binary size study average effect error increased by .061 points and in the binary serial study it dropped by .094. Giving each of the 2,472 binary cases equal weight puts the reference ahead of both new losses on CATE and ATE. For the 960 continuous cases and 960 RMST cases the direction of the CATE changes remains the same as in the table.

Under exactly constant differences, the standard deviation of the predicted effects with the reference and projected loss respectively was .677 and .692 for binary, .055 and .054 for continuous, 1.087 and 1.108 for RMST. These pool variances equally across collections with constant cases. There is no evidence of a large correction for over- or under-personalization. Keep the original model for the [primary comparison](pfn_reserved_histories_2026-12-19.md) and recheck these losses using the same reader and prediction bank on fresh records.
