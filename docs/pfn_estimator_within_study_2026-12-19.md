# Can the language model distinguish patients within a study?

A clinical encoder that recognizes a study may learn its average outcome and treatment effect. A different decision is at stake when two patients in **the same study** ask how they might fare on each treatment. This experiment uses a loss that gives zero credit for a prediction that is constant in each cohort.

## How large is the shortcut?

We fit one average midpoint and one average arm difference in each of the 384 auxiliary [randomized tasks](pfn_estimator_trial_reader_2026-12-19.md). No text or other patient information is used. Each constant is the average of the working target across 19,964 training patients. The table gives reductions in the mean squared working loss on 2,349 different patients, relative to always predicting zero. The zero is on the independently standardized scale. Positive is better. All methods use the same patient partitions.

| Method | Midpoint | Arm difference |
|---|---:|---:|
| One constant per trial | .00083 | .06339 |
| One constant per trial and cohort | .00235 | .06138 |
| Trained linear projection of the text | .07730 | .07545 |

The trial average alone achieves 84% of the text model's reduction in the difference loss. This ratio concerns the **training task**. It gives neither a percentage of true treatment-effect variance explained nor a success rate for patients. The midpoint score by contrast shows the reader can learn beyond these constants. In this pilot splitting the arm constants by cohort actually costs a little, as the estimates use fewer patients.

## A within-cohort objective

Use exactly the [same sequence network](pfn_estimator_sequence_2026-12-19.md). In one cohort of one trial let $A_i$ be the independent fair treatment coin for person $i$, and $Y_i$ the single standardized observed response. Write $M_i$ and $D_i$ for the true midpoint and difference of the conditional arm means. The patient's notes are inputs to a model with trial outputs $m_i,d_i$. Its arm prediction is $p_{ai}=m_i+(a-1/2)d_i$.

Take two patients assigned to the same arm. Compare the difference of their predicted outcomes with the difference of their observations. Subtract the squared error of always predicting no difference between these two patients. Using $\Delta p_{aij}=p_{ai}-p_{aj}$, this yields the following sum over **ordered pairs** in a cohort of size $n$.

$$
L=\frac{1}{n(n-1)}
\sum_{a=0}^1\sum_{i\ne j}
\mathbf{1}(A_i=A_j=a)
\left[(\Delta p_{aij})^2-2\Delta p_{aij}(Y_i-Y_j)\right].
$$

For a fixed predictor the probability of either specific shared assignment is $1/4$. The expectation of the observed difference, conditional on that assignment and the patient histories, is the arm mean difference across the two patients. Also $\sum_{i\ne j}(z_i-z_j)^2=2n(n-1)s^2(z)$ where $s^2$ is the sample variance with denominator $n-1$. The cross terms between midpoint and contrast cancel when summing over the two arms. Therefore, averaging over the randomization and responses,

$$
E[L]=s^2(m-M)-s^2(M)+
\frac14\{s^2(d-D)-s^2(D)\}.
$$

The expectation holds for fixed predictions before seeing a fresh assignment and response, for example on separate validation patients. Adding a constant to a trial's midpoint or contrast in this cohort changes no score. It follows that the objective can train a representation for treatment differences while being intrinsically unable to estimate their absolute levels. The downstream study model must still estimate the mean effect and arm means on the current study.

This is a pretraining method for independent, equiprobable assignments and observed endpoints. An application with confounding, covariate-dependent treatment probability, incomplete follow-up or many records for the same patient does not justify the displayed expectation without further assumptions.

### Implementation and checks

* The [implementation](../oci/note_learning/relative.py) uses one reduction per arm, without enumerating pairs. For example the pairwise sum of squared differences in an arm is twice that arm's size times the sum of squared deviations in it. Singleton or absent arms contribute zero.
* A training batch contains patients chosen at random from one cohort. We form the batches before considering record lengths. The cohort identifier is used only for grouping. Each training patient appears once per epoch. Different terms sharing one person are correlated. The number of pairs is not an independent sample size.
* For validation, center the two predicted outputs within the entire validation subset of each cohort, including across batches. The centered midpoint and difference losses use the same unbiased working targets as the first sequence experiment, with the $n-1$ correction. Weight each cohort in proportion to its size. Use a quarter weight on the difference term. The loss scale changes from the first experiment so compare on common transfer tasks.
* An [exhaustive test](../tests/test_estimator_relative.py) enumerates the 32 assignments for five individuals, computes observed outcomes for each, and checks the equality for both the loss and its gradient. Other tests verify invariance to adding offsets, and that batching drops no patient or mixes cohorts.

## Reproduction

Use the [sequence pilot inputs](pfn_estimator_sequence_2026-12-19.md) and run these commands in the same working directory.

~~~bash
indices=(0 1 2 3 4 5 6 7 8 10 11 12 13 16 17)
python -m scripts.estimator_lab.trial_mean --indices "${indices[@]}"
loc=lab/neural/relative
python -m scripts.estimator_lab.sequence_trials "$loc" --relative --effect 0.25 --indices "${indices[@]}"
python -m scripts.estimator_lab.sequence_read "$loc/best.pt" "$loc/values" 0 1 --bf16
python -m scripts.estimator_lab.neural_information lab/neural/relative_info 0 1 \
    --models relative --views learned_sequence
~~~
