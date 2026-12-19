# Can observed treatment outcomes teach a reader where to look?

A model may recognize the same patient across two notes and still miss a finding that changes treatment response. Here we train the reader by asking it to predict outcomes of new patients in randomized studies. We can train through a small regression fitted to each study. The deployed treatment estimator is a different, frozen model. That distinction matters when interpreting a gain in the training experiment.

## The observations

The [trial simulator](../scripts/estimator_lab/chart_trials.py) puts the same auxiliary patients into many different studies. Each study gives each person one randomized treatment and one factual result. This is a strong source of supervision. It requires no labels for the traits in text, but it is far richer than routine data on a single clinical question. The patient count is the number of distinct people. Repeating randomization on the same charts does not increase it.

The training observations are dated text, the study grouping, the assigned arm $A$ and the observed outcome $Y$. Auxiliary trials have fair, independent assignment and complete endpoints, including restricted event times. The reader has no input for a clinical label, variable role, counterfactual, propensity, effect or mechanism. Center and scale each trial's endpoint on a separate sample excluded from fitting batches. In these units let $m(x)$ be the average of the two conditional means and $d(x)$ half their difference. Then

$$
E[W\mid X=x]=\big(m(x),d(x)\big),\qquad W=\big(Y,(2A-1)Y\big).
$$

This identity depends on the randomization design. Signed outcomes from a confounded study would give a different target. Even at randomization the second response has high variance because it includes prognostic variation.

## How the loss works

1. A [shared neural network](../oci/note_learning/similarity.py) sees the frequency and timing distributions of each unit in a vocabulary learned from the study. Its output chooses a weighted combination of log count, presence and relative age for each unit. The identity variant also learns embeddings of the constituent subwords.
2. In a training episode take 288 context patients and 96 held patients from the same auxiliary population. A ridge model predicts each of the two responses for each trial. The two penalties are learned by gradient descent, with a lower bound of 0.1 after scaling the centered kernel to mean diagonal 1. The feature network receives gradients **through** this regression.
3. For predictions $p$ and held observations $W$ in one response column, center each across the $q$ held patients. Compute the gain over a constant,

$$
G=\frac{1}{q-1}\sum_i\left[2(p_i-\bar p)(W_i-\bar W)-(p_i-\bar p)^2\right].
$$

For iid held observations independent of the fit, this estimates $2\,\mathrm{Cov}(p,E[W\mid X])-\mathrm{Var}(p)$. Even with pooled unlabeled covariates, conditional on the covariates and training responses, the expected cross term uses the conditional mean of each held response. Predicting variation where none exists is penalized. A constant scores zero. Optimize the average of $G_m+2G_d$ across trials. This gives half as much weight to a squared full treatment difference in the same units as to the squared midpoint. These gains are in squared standardized units, not percentages of effect variation explained.
4. During auxiliary fitting, all histories in a population can inform its vocabulary and usage estimates. Held labels are used only for the loss. The final evaluation builds a new vocabulary, weights and a principal component basis on context histories alone. Query text cannot alter them. The deployed estimator sees only the resulting coordinates, plus factual study data.

## Giving each patient a turn as the held observation

In a second experiment let $K$ be the centered and scaled Gram matrix of an episode of size $n$. For fixed ridge penalty $\lambda$, the residual matrix including an unpenalized intercept is

$$
R=\lambda(K+\lambda I)^{-1}-\mathbf{1}\mathbf{1}^\top/n.
$$

The leave-one-out prediction for patient $i$ is $-\sum_{j\ne i}R_{ij}W_j/R_{ii}$. We set the diagonal of the weight matrix to zero explicitly. This is equivalent to refitting the ridge after omitting patient $i$ with the penalty scale fixed by the unlabeled episode. The comparison is to the mean of the other patients' responses. Take the mean reduction in squared error. Avoid centering the predictions across patients here because the other predictions can use $W_i$. The resulting gains and those of the preceding split have different baselines. The [tests](../tests/test_estimator_trial_transfer.py) check against brute-force refitting, perturb each omitted response and check derivatives.

## A portable language reference

A term can contain evidence precisely because it varies a great deal in a particular study. A [small reference table](../oci/note_learning/reference.py) stores two empirical moments of log counts per ordered subword sequence from auxiliary cohorts. A sequence never merged in a study has zero count there, even if its parts occur in the text. This estimates usage under the learned segmentation. A background from other cancer families is used during fitting. A new cohort uses the aggregate of all fitting families.

As a control, rescale each log count by the inverse square root of its reference variance plus 0.01. Extract principal components of those centered measurements and compare with a network allowed to change their relative weights and mix in presence and age. The reference control learns its vocabulary and covariance without a treatment outcome. Neither version looks for a named finding.

## First check

A 360-update test used four bile duct cohorts and evaluated on a colon cohort. Training moved the gain for the midpoint from 0.02060 to 0.03232. For the half difference it moved from −0.00131 to −0.00066. The zero benchmark was still better for differences. In a separate test on a held esophageal cohort with a reference vocabulary, a 600-update fit gave 0.03155 for the midpoint and −0.00053 for the half difference. Training can succeed at a combined objective by learning primarily about baseline risk. We need to measure the two components separately.

### More patients per training example

Two matched runs used the same four fitting cohorts with 10,632 distinct usable records, and the same 4,096 esophageal patients to sample validation episodes. Each held score averages four sampled groups that can overlap. A training step sampled a cohort and either 384 or 1,350 distinct patients. The two models each trained for 500 steps using all leave-one-out predictions. The larger run also saw more records per step and used more computation.

| Group size | Midpoint gain | Half-difference gain |
|---:|---:|---:|
| 384 | .03754 | −.000641 |
| 1,350 | .06372 | .000328 |

This supports a sample-size concern. It gives only weak evidence for learning treatment variation in the auxiliary setting. The effect component remained small in both conditions.

### Full fitting panel

We used 23,181 patients from 16 cohorts for learning, an independent group for scaling, and 6,094 patients across five pancreatic cohorts for selecting the best checkpoint. These are the same populations for both learning objectives. After selection we applied each reader to breast and liver charts with 4,096 context and 512 query patients per cohort. All six alternatives below include 48 shared, [trial-oriented directions](pfn_estimator_trial_axes_2026-12-19.md) and 128 locally fitted directions.

The first two columns report mean out-of-context $R^2$ for clinical measurements in the normal wording condition. The final columns report estimated effect information in percent for binary, continuous and RMST endpoints. These are diagnostics. Neither the information scores nor the clinical labels enter the model fits.

| Method | Cancer-specific R² | General R² | Usual wording | Prescribed wording removed |
|---|---:|---:|---:|---:|
| [Similarity alignment](pfn_estimator_similarity_2026-12-19.md) | .008 | .680 | 10.2 / 11.2 / 14.3 | 9.8 / 11.1 / 13.6 |
| Alignment with identities | .122 | .711 | 12.2 / 13.3 / 16.5 | 11.7 / 12.6 / 15.4 |
| Held-out prediction | .094 | .691 | 11.3 / 13.1 / 15.1 | 9.5 / 11.5 / 13.7 |
| Held-out prediction with identities | .420 | .714 | 23.3 / 25.7 / 26.1 | 11.3 / 12.1 / 14.0 |
| Held-out prediction with reference | .297 | .683 | 25.9 / 28.8 / 29.8 | 10.6 / 12.1 / 13.9 |
| Empirical reference | .513 | .637 | 28.3 / 31.3 / 31.7 | 16.4 / 18.3 / 19.0 |

Learning identities helped on common measurements. Learning every weight through the auxiliary prediction loss cost some useful local information relative to empirical weighting. These goals need not agree when a feature is rare across training populations. The [incremental learning experiment](pfn_estimator_additional_2026-12-19.md) investigates this tradeoff.

## Reproduction

Use the [study language preparation](pfn_estimator_similarity_2026-12-19.md), the independent set of 1,536 randomized tasks and empty output directories.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.estimator_lab.population_prior lab/similarity/other
for tag in transfer transferID weighted; do
    train=()
    readargs=()
    if [[ $tag == transferID ]]; then train=(--identity); fi
    if [[ $tag == weighted ]]; then
        train=(--background lab/similarity/other)
        readargs=("--background" "lab/similarity/other")
    fi
    base=lab/neural/$tag
    python -m scripts.estimator_lab.fit_transfer "$base" "${train[@]}"
    python -m scripts.estimator_lab.read_similarity "$base/best.pt" "$base/values" 0 1 \
        --shared lab/neural/axesrelative/values "${readargs[@]}"
    python -m scripts.estimator_lab.neural_information "${base}_check" 0 1 --models "$tag" \
        --views learned_similarity learned_plain learned_shared
done
python -m scripts.estimator_lab.read_similarity lab/neural/weighted/best.pt \
    lab/neural/empirical/values 0 1 --shared lab/neural/axesrelative/values \
    --background lab/similarity/other --empirical
python -m scripts.estimator_lab.neural_information lab/neural/empirical_check 0 1 \
    --models empirical --views learned_similarity learned_plain learned_shared
for size in 384 1350; do
    python -m scripts.estimator_lab.fit_transfer "lab/neural/loo$size" \
        --fit 1 2 3 5 --hold 9 --loo --batch "$size" --steps 500 --evaluate 100 --repeats 4
done
~~~
