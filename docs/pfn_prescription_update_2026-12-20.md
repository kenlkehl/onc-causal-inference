# What do prescribing patterns explain about errors in the outcome model?

December 20, 2026 · Development study on synthetic records

The [prescribing study](pfn_treatment_cells_2026-12-20.md) identified variable combinations that predicted which treatment a patient received. Reweighting the responses using those combinations improved several estimates of average benefit when the original variables were available. With learned features from clinical notes it often made estimation worse. An outcome model might already capture some of the imbalance. We can look for prescribing patterns associated with **errors left over after predicting the response**.

## A common correction and a separate question about benefit

Suppose the patient characteristic $h(X)$ makes treatment more likely and raises both potential outcomes by the same amount. A model that misses it might assign the higher outcomes to treatment. Correcting this error calls for a prognostic term shared by both arms. Whether patients respond differently to treatment is a separate question.

Divide the study into three folds independently of treatment. Fit the [existing hybrid](pfn_estimator_training_2026-12-18.md) on each two thirds. Predict both arms for each held-out patient. Write $M_i$ for the midpoint and $D_i$ for the difference of that patient's predictions. In the second fit use their single observed response $Y_i$ and treatment $A_i$. The model is

$$
Y_i=M_i+(A_i-1/2)bD_i+c_{A_i}+U_i^\top\gamma+\epsilon_i,\qquad 0\le b\le 1.
$$

The two free intercepts $c_0,c_1$ can change the average treatment contrast. The term $U^\top\gamma$ adjusts prognosis for both treatments. The fitted $b$ can dampen predicted differences in benefit between patients, including down to zero. This scalar cannot discover a new ordering of patients. If $b$ is fixed at one, the fit can still correct a missed prognostic pattern. For binary outcomes and restricted mean survival time, the final bounds can also affect patient ordering.

**Which measurements enter $U$?** The assignment analysis uses study covariates and **all treatment labels**, with outcomes withheld. The top joint assignment model must beat the pooled model by its prior-adjusted integrated likelihood. If it does not, every version returns the standard full-study fit. Otherwise the following variables enter the regression.

* Each of the $p$ varying standardized ranks and missing-value flags scaled by $1/\sqrt{2p}$.
* For each of the six leading groups with working posterior mass $w\ge10^{-6}$, hard cell indicators and products of linear interpolation weights. Scale the interpolated block to match the hard block's sum of squares in the study. Multiply both by $\sqrt{w/16}$. All bin edges, scales and missing categories are determined on study participants.

Selection can overfit assignments. The new regression is a second fitted model, so the errors it sees cannot be used as an independent test of its own performance. Only predictions on new patients count for assessment.

## Solving the constrained regression

Minimize the sum of squared residuals plus $\|\gamma\|^2$. Subtract arm-specific means from $U$, $Y-M$ and $(A-1/2)D$, calling the results $X,z,t$. This eliminates the free intercepts. After minimizing over $\gamma$ the loss is $(z-bt)^\top R(z-bt)$ with

$$
R=I-X(X^\top X+I)^{-1}X^\top.
$$

Take $b=t^\top Rz/(t^\top Rt)$ truncated to $[0,1]$. If the proposed contrast has no variation within arms, choose zero and estimate the difference using the intercepts. The [implementation](../oci/representation_lab/prescription_update.py) fits two right-hand sides at once. For each new patient apply the correction using the average of the three sets of first-stage predictions. Use a fixed treatment label of 0 and then 1 to get both arm predictions.

This is a factual prediction criterion. If the prognostic adjustment misses a confounder, errors in the two arms can still differ systematically. Poor overlap limits what the model can learn, and the common correction may be inadequate if errors vary independently in the two arms.

For survival outcomes, estimate event and censoring rates on complementary folds, as in the [projection experiment](pfn_calibrating_contrasts_2026-12-20.md). Use the corrected working response in units of the chosen horizon. A poor model of censoring can produce large errors. All 864 complementary training subsets had follow-up support in both arms.

## Comparison

Use exactly the same six oncology populations, observations, outcomes and policies as in the prescribing study. The hypothesis and analysis here follow the earlier findings on these patients. They are exploratory. Each simulated study has 4,096 participants and 512 new patients. Compare complete documented variables and learned note features separately. Within each representation, every method uses only pretreatment features, observed treatments and factual follow-up. The scoring program uses simulated arm means only after forecasting.

| Version | Estimate when assignment search is active |
|---|---|
| Reference | Original full-study hybrid |
| Folds | Average forecast over three smaller fits |
| Balanced | Folds plus the mean residual in each arm using the previous mixture of balancing weights |
| Linear | Constrained regression using only the standardized marginal features |
| Shared | Full regression with $b=1$ |
| Calibrated | Full regression with $b$ estimated |
| Increment | Reference plus the difference between Calibrated and Linear before restricting outcome ranges |

The main comparison is **Calibrated against Reference** for errors in the average and patient effects when a pair or triple influences treatment and prognosis together. In these two settings treatment has no real effect. Compare also against Linear and Shared to separate the contributions of selected interactions and treatment-effect shrinkage. Inspect each arm's error and calibration. Check for damage under real effect modification, different causes of prognosis and prescribing, and randomized treatment. For sensitivity to the mechanisms, resample the four draws within each population 4,000 times. Keep all matched cases from a draw together. These intervals do not include sampling new populations or patients.

## Reproduction

Run after the [assignment experiment](pfn_treatment_cells_2026-12-20.md). The initial assignment analysis and all derived corrections have separate protocols. The protocol digest was `0cb58ee41bdbeeea54dd5a9f96560946963737d2208620b629ff7c135a7ab3d8`.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=lab/reader_work/prescription
run=(python -m scripts.estimator_lab.prescription_studies "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
python -m scripts.estimator_lab.prescription_report "$d" --frozen "$key"
python -m pytest -q tests/test_prescription_update.py
~~~

## Findings

In the 48 selective-prescribing conditions per outcome with no true benefit, the answer depended on what the model could observe. Each cell shows the root mean squared error of Reference followed by Calibrated. Binary results use percentage points, continuous results use noise standard deviations and RMST results use percentage points of the horizon.

| Outcome and input | Patient effect | Average effect | Arm predictions | Arm calibration |
|---|---:|---:|---:|---:|
| Binary, measured | 7.78 → 4.31 | 4.27 → 2.81 | 9.89 → 7.57 | 4.83 → 3.34 |
| Binary, notes | 11.54 → 11.67 | 7.96 → 9.23 | 15.17 → 16.59 | 6.09 → 8.29 |
| Continuous, measured | .543 → .290 | .273 → .124 | .569 → .341 | .256 → .114 |
| Continuous, notes | .743 → .742 | .467 → .510 | .876 → .885 | .366 → .380 |
| RMST, measured | 7.76 → 4.07 | 4.29 → 1.93 | 9.87 → 6.68 | 4.93 → 2.83 |
| RMST, notes | 12.47 → 12.39 | 9.13 → 9.76 | 15.56 → 16.24 | 6.53 → 7.63 |

With the original measurements the change in binary average-effect error was −1.46 points (95% interval −2.19 to −.64 across repeated draws). With notes it was +1.27 (+.79 to +1.79). The corresponding changes in patient-effect error were −3.47 (−4.59 to −2.20) and +.13 (−.39 to +.63). These intervals condition on the same populations and patients.

In the binary note studies the correction reduced error in **variation** between patients from 8.36 to 7.14 points, yet moved the estimated average farther from zero. Those changes largely offset each other in the patient-effect error. A rule that flattens the predicted benefit has an advantage in this particular zero-effect test. I would keep the hybrid as the reference and require gains on genuine effect variation as well as this test before adopting the correction.
