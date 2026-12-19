# How much does protection against false treatment interactions cost?

This is a development check on the model that combines several study estimators. The results use the intermediate fit on a pool of 8,192 broad studies and 2,048 with deliberately limited support. They describe a choice about the tradeoff between the average loss on the simulated training distribution and large errors in some types of study.

## The question

A binary development population with 1,280 patients, only 69 controls, and 500 measurements produced alarmingly different estimated benefits for different patients. Four related treatment mechanisms used those same patients. The pattern was present even under a null. Adding imbalanced studies to training reduced average errors on new training-like cases, yet it left this particular failure. This motivated the [evidence adjustment](pfn_estimator_support_2026-12-18.md).

The correction moves some weight from individual deviations to the response model with a common treatment coefficient. The common coefficient can still yield absolute differences that vary with baseline risk. It leaves the study anchor alone. The average prediction on a **new** set of patients can change if their measurements differ from the anchors, and bounding can change either estimate.

I tested two qualifications to the original correction. Let $p$ be the fraction treated, $P$ the number of input columns, and $R_A^2$ a measure of out-of-fold predictability of treatment. Write $[x]_0^1$ for clipping to the unit interval. Define

$$
D=1-4p(1-p)[1-R_A^2]_0^1,\qquad
I=np(1-p)[1-R_A^2]_{.08}^{1}.
$$

The **overlap** version multiplies the shrinkage scale by $\sqrt D$. Under balanced randomization and no treatment predictability it gives the learned model free rein. The **width** version multiplies that result by $\sqrt{[1-I/P]_0^1}$ so the extra protection only operates when the number of columns exceeds this estimate of information. It is a heuristic. The information in a particular direction can be far greater or less than the aggregate $I$, and $P$ is a poor estimate of effective complexity for highly correlated inputs. All variants below preserve strong evidence in the residual learner, apply only to binary outcomes, and leave the existing combination of treatment-arm midpoints unchanged.

## What happened?

One panel used 192 incomplete-record binary studies from 24 populations. The four unusual cases account for **more than the entire pooled improvement** in centered squared error from the overlap version. The mean result on the other 188 cases went slightly in the other direction.

| Adjustment | Gain on four cases | Gain on 188 others | Pooled gain | CATE error | ATE error | Arm error |
|---|---:|---:|---:|---:|---:|---:|
| Learned weights alone | −169.34% | 1.90% | −11.26% | 5.401 | 3.156 | 8.045 |
| Overlap | 1.70% | 1.74% | 1.74% | 5.204 | 3.181 | 8.012 |
| Width and overlap | −0.04% | 0.15% | 0.14% | 5.242 | 3.199 | 8.018 |

Gain measures the proportion of true effect variation recovered compared with using the model's own average for everyone. Errors are RMSE in risk percentage points. On a separate, 150-study binary development set with much larger effects, the three methods had gains of 40.08%, 39.96% and 40.08%. These checks used simulator truth in the scorer. Choices informed by them need independent evaluation.

I also scored the intermediate model on the **next** 4,096 broad and 2,048 limited-support simulations in the training sequence. Two survival studies lacked follow-up support. The fit had seen none of these 6,144 examples. This check uses one randomized factual outcome per evaluation patient, as in the [training objective](pfn_estimator_training_2026-12-18.md). It estimates differences in expected losses before bounding predictions. These cases are part of the subsequent larger training pool and cannot be used to validate that final model.

| Extra correction | Increase in centered binary effect MSE | Standard error |
|---|---:|---:|
| Original | .000921 | .000153 |
| Overlap | .000623 | .000129 |
| Width and overlap | .000356 | .000094 |

These are squared normalized units on 2,465 binary studies. For example, the .000623 difference times $0.4^2$ is about .000100 in squared absolute probabilities. It is a difference in MSE. Taking its square root would not give the increase in RMSE. The width rule was devised after seeing the original and overlap results on this same panel.

The main tradeoff is clear. Extra shrinkage has a cost on the simulation distribution. It can also keep one rare, weakly supported population from dominating a comparison. The evidence for preventing such failures comes from very few populations. Extrapolation when treatment support is absent remains unsafe under every version.

## Reproduction

Run the following from the experiment directory after building the [factual training blocks](pfn_estimator_training_2026-12-18.md) and intermediate fits. The second command creates the additional weight file. The third reads predictions on all 24 populations and compares the three versions.

~~~bash
python -m scripts.estimator_lab.gate_check lab/guard_check.csv lab/robust_8192_2048.npz lab/gate_8192.npz --binary-variants --wide
python -m scripts.estimator_lab.shrink lab/robust_8192_2048.npz --by-endpoint 1 0 0 --overlap --residual --wide
python -m scripts.estimator_lab.banks --broad --panel clinical --blocks 24 --weights lab/robust_8192_2048.npz lab/robust_8192_2048_or100_0_0.npz lab/robust_8192_2048_wor100_0_0.npz --out lab/clinical_bwidth
~~~

For the last command also make the overlap weight file by omitting the width option from the second command. For the 150 larger-effect cases use the same command with the novel panel, six blocks and a different output location. The four cases have seed 745250 and observational assignment.
