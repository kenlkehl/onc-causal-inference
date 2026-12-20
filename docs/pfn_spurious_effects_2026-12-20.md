# Why the model found different responders when no one benefited

December 20, 2026 · Diagnostic replay on unsealed synthetic studies

In a [study of uncommon treatment responses](pfn_uncommon_benefit_2026-12-20.md) a small group of patients could have a very different prognosis and a much higher or lower probability of treatment. In the control condition analyzed here, **both treatments give every patient the same outcome**. That makes every predicted difference an error.

We compared two ways of representing the same people. The text model had 144 learned text features and 80 features from the numeric reader. The table provided the 78 documented variables used by the simulator, including any missing entries. A patient belonged to the small group if two conditions were satisfied. In one design the two inputs were binary. In the other each had at least eight distinct values and the conditions involved cutoffs. The learner received neither the definition nor the group membership. The controls gave the same patients and response noise a random treatment at the same expected overall rate.

Each row below combines six synthetic oncology populations with 4,096 context patients and 512 additional patients each. We average squared errors equally across populations and take the root. The unit is one response noise standard deviation. The ATE column measures the error in the average benefit among the 512 new patients. CATE measures the error in patient predictions, which includes any common shift in the average. The last column repeats that calculation just within the small group.

| Inputs | Group defined by | Assignment | ATE | CATE | Within small group |
|---|---|---|---:|---:|---:|
| Table | Two binary inputs | Selected | .029 | .029 | .031 |
| Table | Two graded inputs | Selected | .158 | .377 | .906 |
| Table | Two graded inputs | Random | .021 | .021 | .019 |
| Text with numbers | Two binary inputs | Selected | .036 | .147 | .259 |
| Text with numbers | Two graded inputs | Selected | .302 | .450 | .943 |
| Text with numbers | Two graded inputs | Random | .027 | .028 | .030 |

Four of the six selected studies with graded inputs gave patient errors above .40 even with the full table. More complete measurement alone cannot explain away the problem. The estimated difference varied within each group too. The two group means account for 37.5% of the total variation of the predicted effects on the table and 32.7% on text, pooling both designs under selection.

These are particularly demanding cases with strong selection and prognosis aligned in a small group. Only six pairs of scenarios enter the comparison. Different draws also have different assignment strengths and prognosis. This design cannot isolate a universal penalty for using continuous measurements, or establish how often such errors would arise in clinical care.

## Where the variation comes from

The hybrid combines 14 models. Its weights can differ for a study's average effect and for patient differences. For each model $j$, multiply its weight for patient differences by the covariance of its effect with the hybrid's effect on the new patients. These numbers sum to the hybrid's within-study effect variance, since the continuous prediction is a linear combination plus a constant. Components can be negative. This is an accounting identity for correlated predictions. Removing or refitting a component would give a different calculation.

Under selection, the two models explicitly fitting treatment effects to residuals accounted for only 6.4% of the variance with the table and 6.1% with text. One of the direct regression models alone accounted for 50.2% and 46.1%, respectively. A single mechanism can explain both types of error. When the relationship of a measurement to prognosis is poorly approximated, treated patients can look different from controls even after fitting a regression. Allowing the two arms to have different slopes can absorb that difference.

## Would residualizing treatment and outcome be enough?

Fix the estimates of treatment probability $\hat e$ and average observed response $\hat m$ from other patients. Write $p$ and $m$ for the corresponding true conditional quantities given the full measurements. In this zero-effect experiment, for a fresh outcome and treatment at the same measurements,

$$
E[(A-\hat e)(Y-\hat m)\mid X]=(p-\hat e)(m-\hat m),\qquad
E[(A-\hat e)^2\mid X]=p(1-p)+(p-\hat e)^2.
$$

Average each term over the patients of interest and divide the first average by the second. This is the effect a regression on the treatment residual alone would infer in expectation from repeated observations with these fixed predictions. The simulator supplies $p$ and $m$ to **scoring only**. The empirical check replaces the numerator by its factual realization. The fitted predictions use three folds stratified by treatment, so these realizations share training data.

| Input | Fit for treatment and prognosis | Spurious effect over study | In small group | Observed numerator, small group |
|---|---|---:|---:|---:|
| Table | Existing regressions | .163 | 1.641 | 1.594 |
| Table | Boosted trees | .056 | .550 | .493 |
| Text with numbers | Existing regressions | .271 | 2.027 | 1.999 |
| Text with numbers | Boosted trees | .234 | 1.745 | 1.736 |

Entries are root mean squared ratios over all twelve selected studies. These are diagnostics of the regressions used for adjustment. They are distinct from the hybrid's patient predictions above. Trees capture an important part of the missing structure in the table. Substantial bias remains with the text representation. Agreement with the observed residual score can reinforce a false effect when both fitted functions miss the same cause.

## Reproduce

After the clinical panel, run the [replay](../scripts/estimator_lab/selection_null.py) with the same solver. The code checks every matched study and every baseline score before decomposition. All baseline score differences were zero on replay.

~~~bash
out=lab/reader_work/selection_null
python -m scripts.estimator_lab.selection_null "$out" --indices {0..5}
python -m scripts.estimator_lab.selection_null "$out" --report
python -m pytest -q tests/test_selection_null.py
~~~
