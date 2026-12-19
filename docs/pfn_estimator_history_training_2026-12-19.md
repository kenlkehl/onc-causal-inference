# Can a treatment model learn the error pattern of its own text reader?

Even if a text reader measures a clinical characteristic well, a new context can contain several redundant measurements, a noisy proxy, or no mention of a characteristic that influences treatment choice. A study learner trained on small, clean tables might be overconfident in that situation. This development experiment gives the learner examples of the actual patient representations at training time.

## Design

Use the [portable neural reader](pfn_estimator_learned_inference_2026-12-19.md). Freeze it, including its vocabulary and its training on independent randomized outcomes. Fit the study-specific transformation using only the histories of context patients in each study. The output is 64 shared and 64 local measurements. Neither transformation is informed which clinical characteristics are relevant to an outcome.

The five auxiliary cohorts with at least 4,864 histories provide the training material. Bile duct, colon, esophagus and myeloma histories train the study learner. Pancreatic cancer histories select the epoch. The auxiliary cohorts are disjoint from the development cancers and the separate, locked comparisons. Previous stages of learning the reader can use the auxiliary histories. The patient split described here applies to study learning.

In each cohort use **1,280 or 3,840** context patients with a separate **1,024** randomized patients for supervision. The smaller contexts are subsets of the larger ones. Reserve the same randomized patients at both sizes. We reuse patients for many independent trials. Four cohorts imply 19,456 distinct people available for fitting, despite the much larger number of outcomes we can simulate.

The [simulation](../scripts/estimator_lab/history_episodes.py) draws assignment, prognosis and treatment effects from different functions of a private table. Each function combines terms of up to three characteristics, including thresholds, products, saturating and periodic functions. This limit applies to each term before response links. The choice of treatment can depend on the same characteristics as prognosis or it can be randomized. The design includes exact nulls, constant coefficients and treatment modification of varying size and sign. A constant coefficient can still yield heterogeneous absolute benefit on a nonlinear scale.

* Binary studies use probability, logit or probit models. Continuous studies include varying scales, noise levels and heavy tails.
* Survival studies use changing hazards, possible reversal of an effect, varying horizons and right censoring in the context. The response for training is observed restricted time with complete follow-up in the randomized sample.
* Each patient contributes one assigned treatment and one response per simulated study. The [training interface](../scripts/estimator_lab/neural_moments.py) supplies only the histories' representations and context treatments and observations as predictors. The separate randomized sample supplies the [factual training loss](pfn_estimator_iterations_2026-12-19.md). It never supplies the private table, assignment formula, response curves or patient treatment differences.

We compare the same architecture with and without additional training. Choose the epoch on randomized response loss in the reserved auxiliary cohort, including the option of zero updates. Evaluate separately on the development histories and tabular challenges. Gains on these known test cases are exploratory. Neither training on the reader's errors nor using randomization in other studies establishes adjustment for unseen confounders.

## Results

The model with additional training reached its best score on the pancreatic cohort after 15 of 24 epochs. The randomized training objective improved from −.256 to −.282. This improvement failed to carry over consistently. The table uses the compact learned reader in six other cancers, 30 simulated studies per endpoint and 4,096 context patients per study. Each row compares **before / after** the extra training. Errors are root mean squares. Gain measures the percentage reduction in squared error in centered effects relative to a constant. Units are percentage points, continuous noise units or percent of the RMST horizon.

| Outcome | Gain (%) | CATE | ATE | Patient arm error | Arm calibration error |
|---|---:|---:|---:|---:|---:|
| Binary | 9.3 / 9.8 | 7.77 / 7.96 | 2.11 / 2.78 | 12.86 / 12.87 | 2.56 / 2.73 |
| Continuous | 20.3 / 19.0 | .28 / .29 | .09 / .11 | .58 / .58 | .09 / .10 |
| RMST | 18.4 / 17.0 | 9.22 / 9.62 | 1.66 / 2.99 | 11.44 / 11.53 | 2.43 / 2.79 |

Estimated differences between people were about as accurate on binary outcomes, but the estimates for the overall study moved further from the truth. A similar tradeoff occurred with 576 clinical tabular challenges. For example, the RMST gain improved from 15.0% to 20.7% while ATE error rose from 2.87 to 3.88. On 648 stress cases with different tabular and distributed measurements, binary ATE error instead fell from 4.62 to 3.97. In the 24 exact cancellation cases, centered gain fell from 78.4% to 72.5%.

The intervention changes the distribution of diseases, number of studies, treatment and response mechanisms and the representations used for fitting. The improvement in the reserved training cohort could reflect any of these. There is little reason to replace the previously selected model based on this experiment. Treat performance on the six development cancers as exploratory.

## Reproduction

From the working directory in the [study learning recipe](pfn_estimator_iterations_2026-12-19.md), use the same auxiliary files as the [learned reader](pfn_estimator_learned_inference_2026-12-19.md).

~~~bash
python -m scripts.estimator_lab.history_contexts lab/histories/contexts
for i in 0 1; do
    python -m scripts.estimator_lab.neural_moments lab/evidence/patients "$i" \
        --refine --histories lab/histories/contexts --start 83360291
done
python -m scripts.estimator_lab.neural_study_fit lab/evidence/patients lab/learners/onNotes \
    --paired --steps 3 --rate .0004 --memory .25 --epochs 24 \
    --initial lab/learners/paired/best.pt
~~~

Repeat the four evaluation commands in the linked recipe with `--variants onNotes paired` and a new working directory for the results.
