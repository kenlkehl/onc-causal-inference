# Should the treatment estimator adjust its weights for each person?

December 20, 2026 · A controlled test with one observed outcome per patient

The [current estimator](pfn_estimator_training_2026-12-18.md) fits a set of methods in each new study. Each method makes separate predictions for each patient. A network chooses how much to trust the methods, based on what it sees in the study as a whole. The same weights apply to every patient in that study. There are separate weights for the overall outcome, variation in prognosis, average treatment benefit and variation in benefit.

We can ask whether it helps to let those weights depend on the person. Two people in one study might have the same estimated effect, but all the methods agree about one person and differ substantially about the other. This experiment gives a network that information and tests whether it puts it to use.

## What could be learned from a single outcome?

In each historical simulation there is a separate group of patients assigned treatment by a fair coin. These people take no part in fitting the methods within that study. A learner sees **one** response per person, together with their assignment, only when computing the training loss. All the methods and the adjustment network have already made both of their predictions by then. The predictions have no access to the outcome formulas or the true patient-level effects.

Write $m_0,m_1$ for the frozen model's predictions and $\mu_0,\mu_1$ for the two unknown conditional mean outcomes. Use the same transformation of the outcome units in both arms. For an assignment $A$ and response $Y$, put $R=Y-m_A$. Given the history and all information used to fit the study predictors,

$$
E[R]=\frac{\mu_0+\mu_1-m_0-m_1}{2},\qquad
E[2(2A-1)R]=(\mu_1-\mu_0)-(m_1-m_0).
$$

Call the two observed quantities on the left, inside the expectations, $S_m$ and $S_t$. Suppose the network adds $h$ to the midpoint of the two predictions and $g$ to their difference. Its change in squared error for the midpoint and for the treatment effect has unbiased estimates

$$
h^2-2h S_m,\qquad g^2-2g S_t.
$$

The same construction with averages over the people in each randomized group estimates the change in squared error of each population average. The averages target this particular set of patients. A small group adds sampling variation. The mean squared error across the two arm predictions changes by the midpoint term plus one quarter of the contrast term. Subtracting the study-average contrast term from the individual contrast term isolates the change in error for person-to-person variation in benefit.

This comparison needs no true conditional means, even for a check of the fitted model on unused randomized patients. It requires the fair randomization in the historical training sample and a response observed on the intended scale. It would be invalid to apply these formulas directly to censored follow-up or treatment by indication. For restricted mean survival time the simulated training response in the randomized group is event time restricted at the study horizon. The separate patients used to fit the treatment estimators can have censored follow-up.

## What actually changes?

* **Reference** uses the previously trained study model with 14 methods.
* **Study** adds a small network that sees 120 study descriptors and the four existing sets of 14 weights. The network can increase or decrease each method's contribution to the two kinds of person-to-person variation. It uses identical coefficients for all people in a study.
* **Individual** also sees how far the methods' predictions are from their usual levels, how far they differ from the reference combination, and the size of the reference prognosis and contrast for the particular person. The network sees magnitudes. It applies signed coefficients to signed deviations, so that an isolated reversal of the sign of all treatment contrasts reverses the adjustment when the study descriptors and weights are held fixed. A single prediction never depends on who happens to come with the patient at inference time.
* **Half** averages the reference predictions with the individual predictions. This checks how much the conclusions depend on the size of the learned correction.

Both trained versions start at the reference, use the same training studies and have the same two hidden widths of 48. Only the individual model includes a projection for the extra patient inputs. The update to a midpoint or contrast cannot exceed 0.35 in normalized units before arm bounds. Binary outcomes use 0.4 as the unit. Restricted survival uses 0.4 times the time horizon, and continuous outcomes use the observed study standard deviation. We constrain each final arm prediction to its permitted range. The [implementation](../oci/representation_lab/patient_update.py) and [tests](../tests/test_patient_update.py) give the precise conventions.

## Training and validation

The comparison uses new historical samples. The [data builder](../scripts/estimator_lab/update_data.py) recalculates the forecasts of all 14 methods. It stores only the study descriptors and weights, deviations, reference predictions, a bounded-outcome indicator, randomized treatment assignments and residuals. We exclude a study if the reference methods lack the required support over follow-up. The experiment requests 8,192 studies with 768 randomized patients per study. A fixed permutation allocates six eighths of the designs to training, one eighth to epoch selection and one eighth to a final comparison before any support exclusions.

The [fitting code](../scripts/estimator_lab/update_fit.py) weights the midpoint and contrast terms at 1 and 0.75 for individuals, and 1 and 1.25 for averages. The average treatment effect gets extra weight because the adjustment is allowed to change it. Select the lowest validation loss, including the original model at epoch zero. Fit with three initializations and average the three sets of arm predictions before scoring. The final randomized comparison reports mean changes in squared error and their standard errors across independent supported studies. Negative changes favor the adjustment. The four methods are fixed before that comparison.

## Evaluation on earlier development studies

The [separate scoring script](../scripts/estimator_lab/update_evaluation.py) uses the same seven collections of 4,392 development conditions as the [calibration comparison](pfn_residual_calibration_2026-12-19.md). It loads each earlier study's predictions, applies the frozen adjustments and then consults the true conditional means. It verifies all the saved measurements for the reference on every example. The primary development summary gives each collection equal weight within an outcome. Additional views give each case equal weight, separate constant effects from varying effects, stratify by context sample size and omit one source collection at a time. Repeated conditions that share patients make naive standard errors over these cases inappropriate.

These studies use percentage points of risk for binary outcomes, standard deviations of the outcome noise for continuous outcomes and percentage points of the time horizon for restricted survival. All measurements here are exploratory. They do not change the choices in the [separate comparison with reserved patients](pfn_reserved_histories_2026-12-19.md).

## Reproduction

The starting model is in `research_models/learned_history_large/regression.npz`. The final command assumes the seven earlier collections of method predictions are available as in the calibration comparison. The simulation work can be split with `--parts K --part j` for each integer from 0 to K−1 on the second call to the data builder. Set the BLAS thread count to one per worker.

~~~bash
d=lab/reader_work/person
build=(python -m scripts.estimator_lab.update_data "$d/observed")
key=$("${build[@]}")
"${build[@]}" --frozen "$key"
learn=(python -m scripts.estimator_lab.update_fit "$d/observed" "$d/fit" --frozen "$key")
"${learn[@]}"
"${learn[@]}" --inspect
python -m scripts.estimator_lab.update_evaluation "$d/fit" "$d/summary" --frozen "$key"
~~~

The simulation protocol has SHA-256 `265c1aff57020d029605564a55e03848fa3252e7569f9a6fa5863953d5dc8009`.

## What did the randomized patients tell us?

There were 8,189 usable historical studies out of 8,192. The learner trained on 6,141 and selected its training duration on 1,024 others. The comparison used 1,024 untouched historical studies, each with 768 randomized patients. The final set comprised 421 binary, 298 continuous and 305 RMST studies. Each model made both predictions before the scorer used the assigned treatment and single observed outcome.

The table gives **changes in mean squared error multiplied by one million** in the normalized training units. Standard errors across studies are in parentheses. Negative values favor the model named in the row. The first three rows compare with Reference. The last row asks what access to the individual predictions added on top of Study. The first column averages the error of each arm over patients. The last column asks how accurately each model estimated the two study-wide arm averages.

| Comparison | Arm predictions | Patient benefit | Average benefit | Benefit after removing the mean | Arm averages |
|---|---:|---:|---:|---:|---:|
| Study | −600.6 (78.5) | −232.0 (116.3) | 0.9 (5.6) | −232.8 (116.4) | 7.3 (4.2) |
| Individual | −1102.7 (91.1) | −477.8 (148.4) | −70.8 (31.7) | −407.0 (143.9) | 22.4 (14.5) |
| Half | −780.3 (47.6) | −383.3 (77.9) | −44.0 (15.9) | −339.2 (75.5) | 4.7 (7.2) |
| Individual versus Study | −502.1 (54.5) | −245.8 (88.7) | −71.7 (31.4) | −174.2 (80.7) | 15.1 (14.2) |

Individual improved the measured historical loss over Study on arm forecasts, average benefit and variation in benefit. The loss on the two average arm levels moved slightly in the other direction, with uncertainty of about the same size. Study averages and average benefit measure different things. A model can miss both arm levels by similar amounts and still give an accurate treatment difference.

The treatment signal in this comparison was less precise within each outcome type. For example, in the binary simulations the change for Individual versus Reference was −.57 squared percentage points with standard error .38. This comes from multiplying the change of −.000354 in normalized squared error by $40^2$. One cannot infer a decrease in root mean squared error of .57 points from that calculation. In the RMST experiments the corresponding change was −1.35 squared percentage points of the horizon, with standard error .47.

## Did the advantage transfer?

The frozen adjustments were scored in 4,392 conditions from seven development collections. The primary summary gives the same weight to each collection that includes the endpoint. There were seven for binary outcomes and four each for continuous outcomes and RMST. The following values are root mean squared errors on the original reporting scales. Unlike the randomized estimates above, these measurements use the simulator’s conditional means for scoring.

| Outcome | Adjustment | Patient effect | Average effect | Arm predictions | Calibration 0 / 1 |
|---|---|---:|---:|---:|---:|
| Binary | Reference | 6.245 | 2.958 | 6.649 | 2.887 / 2.908 |
| Binary | Study | 6.216 | 2.958 | 6.612 | 2.799 / 2.822 |
| Binary | Individual | 6.268 | 2.955 | 6.615 | 2.821 / 2.848 |
| Binary | Half | 6.205 | 2.956 | 6.602 | 2.797 / 2.829 |
| Continuous | Reference | .3016 | .1590 | .3550 | .1265 / .1236 |
| Continuous | Study | .3022 | .1590 | .3555 | .1251 / .1239 |
| Continuous | Individual | .3006 | .1586 | .3552 | .1253 / .1223 |
| Continuous | Half | .3006 | .1588 | .3543 | .1245 / .1214 |
| RMST | Reference | 6.042 | 3.099 | 6.445 | 2.672 / 2.963 |
| RMST | Study | 6.071 | 3.101 | 6.424 | 2.603 / 2.893 |
| RMST | Individual | 6.017 | 3.089 | 6.375 | 2.537 / 2.812 |
| RMST | Half | 6.013 | 3.094 | 6.385 | 2.562 / 2.847 |

The differences in benefit prediction were small and depended on which studies received the most weight. Giving each condition the same weight changed binary patient-effect error from 5.647 for Reference to 5.631 for Individual, reversing the direction in the main comparison. One collection with cancellation of signals had binary errors of 4.02 and 4.45 respectively. In the clinical collection Individual also slightly worsened patient-effect error for all three endpoints. The more consistent improvement was in grouped arm calibration. The evidence supports retaining Reference for the next independent comparison.

The [aggregate archive](pfn_reader_evidence_2026-12-20.zip) contains both weighting schemes in `person/summary` and the historical comparison in `person/fit/factual.csv`.
