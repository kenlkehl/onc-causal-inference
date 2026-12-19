# Finding clinical features the shared reader misses

**Goal.** A clinical measurement can matter in a new study even though its name and its role have never appeared in another study. A generic text encoder can compress it away. Can we teach a model to recognize measurements that supply *additional* information, by observing the associations of text with outcomes in other populations?

The experiment compares two kinds of learning. The first rewards a feature for helping predict an outcome. The second rewards it for what it adds after a shared encoder has already been used. The difference is important because many words predict overall disease burden and intensity of follow-up.

## What reaches the reader

Patients supply dated notes. No dictionary, list of features, chart labels, clinical prompts or clinical parsing rules enter this reader. One [neural branch](pfn_estimator_within_study_2026-12-19.md) reads the ordered subwords in every note and learns from factual outcomes on auxiliary patients. We take 48 [directions learned across auxiliary trials](pfn_estimator_trial_axes_2026-12-19.md).

The other branch learns a vocabulary for the new study from unlabeled context notes. Each unit is a short sequence of subwords. We measure log frequency, presence and average log time before the index among mentions. A small network learns which combination to use. It sees distributions of these measurements across the study, variation relative to an [auxiliary background](pfn_estimator_end_to_end_2026-12-19.md) and optionally a description of how each measurement covaries with other units. The predictor of usefulness never receives a word ID. These are assumptions about what is observable in the text. An important relationship could depend on long-range word order or temporal details the summary discards.

The network estimates two symmetric three-by-three matrices per vocabulary item. For a linear combination of the three measurements with unit coefficient vector $b$, $b^\top A b$ estimates how much response association it will have. We use the leading eigenvector of the sum of the midpoint matrix and twice the half-difference matrix. This is the exact maximum of the predicted quadratic form over unit vectors. Negative maxima get zero weight. The other terms receive weight proportional to a power of their predicted usefulness. Powers 1, 2 and 4 vary how much the representation concentrates on the most promising measurements. Even a high power can be unreliable because extreme estimates are particularly sensitive to error.

Finally, fit 64 principal directions in context, whiten them and use an independent component rotation to concentrate common signals on fewer coordinates. Concatenate the 64 directions with the shared 48. Only after that, fit a [treatment estimator](../research_models/study_effects/README.md) on this study's assigned arms and observed outcomes. A query patient's text cannot change the learned feature extraction. The background, shared encoder and weights of the usefulness network stay fixed when moving to a new study.

## Training without feature labels

There are three distinct learning steps.

1. A separate linear chart encoder learned from 384 trials on the 84,945 auxiliary charts supplies the shared covariates for the training loss. This is a relatively cheap, imperfect model of the information easy to carry across diseases. It is used during auxiliary fitting only. The learned temporal branch is stronger in some respects and differs from this nuisance model.
2. For 1,536 additional randomized mechanisms on the same auxiliary people, compute two working responses per trial. Only treatment and the one observed response per trial are available. The [identity](pfn_estimator_end_to_end_2026-12-19.md) for the outcome and its signed value follows from independent fair assignment. For each population estimate the incremental association of each candidate with these responses. We use pairs of different patients, leaving **both** out of the regression used to adjust them. This keeps a patient's own response out of both adjustment fits for a pair.
3. Regress the two matrices on the distributions of the measurements. We use 16 auxiliary cohorts for estimation and five pancreatic cohorts to choose a checkpoint. Earlier text training on the 384 tasks included pancreatic patients. This makes the stopping set internal to development. The six cancer families used in the downstream development comparison and their relatives are absent from all of this fitting. The full target panel contains 250,767 vocabulary entries across 16 populations. These are highly correlated observations from 23,181 patients.

### Why leave pairs out?

In one trial, let $S_i$ be shared covariates, $z_i$ the three values of a candidate word measurement and $W_i$ the observed working response. Holding the study scales fixed, fit intercepts and ridge predictors of $z$ and $W$ on $S$ using all but patients $i,j$. Write $u_i,u_j$ for the held feature residuals, $r_i,r_j$ for the held response residuals. For $n$ records the matrix target is

$$
\widehat A=\frac{1}{n(n-1)}\sum_{i\ne j}u_i u_j^\top r_i r_j.
$$

For an independent pair and a fixed nuisance fit, the expectation of a summand is $E[u r]E[u r]^\top$. The quadratic form along $b$ estimates the square of a remaining cross moment. It does not require an individual treatment contrast for any patient. We average over trials. Because the fitting samples overlap, the pairs are dependent. Moreover this implementation uses pooled unlabeled covariate statistics. Conditional on all observed covariates and the training responses outside a pair, the held errors have zero cross product in expectation under the simulated randomization. This does not guarantee unbiased squared population partial correlations. The fitted nuisance functions can leave residual dependence. Estimation noise in those functions matters particularly for small studies.

An initial calculation used each full-sample feature residual against an off-diagonal response similarity matrix. In small cohorts the mean among all terms was frequently negative. Projecting after excluding the diagonal can introduce negative contributions from the shared signal, even when a feature has little remaining information. This motivated the explicit pair deletion in the current calculation. The unadjusted comparison uses [off-diagonal centering](pfn_estimator_similarity_2026-12-19.md) with no residualization.

### Computational shortcut

For a centered, scaled design $S$, write $R=I-\mathbf{1}\mathbf{1}^\top/n-S(S^\top S+0.08\,nI)^{-1} S^\top$. For any response matrix $D$ and a pair $C$, the two held residuals are $(R_{CC})^{-1}(RD)_C$. This is the two-row deletion identity for ridge with an unpenalized intercept at a fixed penalty. The implementation combines the two-by-two inverses into matrices, then evaluates all feature cross moments in blocks. A [test](../tests/test_estimator_utility.py) compares the result with explicit refitting on every complementary sample, including collinear covariates and two different response types.

The score is marginal in the remaining measurement. A pure interaction with zero marginal association across every auxiliary trial may contribute nothing. There is no guarantee that the selected subspace contains every modifier, or that association with auxiliary responses identifies a causal role in a new study.

## First two development cohorts

These are **information diagnostics** for breast and liver histories. They estimate the fraction of within-study treatment-effect variation recoverable by a population linear readout of the representation. The evaluation uses the known simulated effects to calculate the score. The learner never gets those effects. This diagnostic can miss nonlinear information and can be noisy. An estimator that receives only factual outcomes may do much worse.

| Reader | Usual wording, binary / continuous / RMST | Prescribed wording removed, binary / continuous / RMST |
|---|---:|---:|
| Learn marginal association | 8.3 / 10.1 / 12.8 | 7.8 / 10.0 / 12.2 |
| Learn additional association, frequency and time distributions | 29.0 / 32.4 / 31.6 | 20.8 / 23.3 / 22.8 |
| Include co-occurrence distributions | 32.9 / 37.1 / 36.7 | 15.4 / 17.7 / 18.2 |
| Include co-occurrence, square weights | 34.0 / 37.7 / 37.6 | 14.1 / 15.7 / 17.0 |
| Include co-occurrence, fourth power | 32.1 / 35.3 / 36.2 | 10.6 / 12.1 / 14.7 |
| Existing reader | 34.0 / 37.5 / 37.7 | 9.8 / 10.9 / 14.6 |

For the additional-association reader with co-occurrence inputs, the mean held-patient $R^2$ for eight cancer-specific findings with the usual wording increased from .506 at power 1 to .630 at power 2 and .658 at power 4. Recovery of general measurements moved from .668 to .641 to .613. The increase in concentration therefore comes with a cost. After deleting prescribed wording the power-1 model had disease-specific $R^2$ of only .044. The information gain in that condition can reflect general measurements and remaining textual clues. Deletion itself changes the documentation. It is an artificial perturbation.

## Do the treatment predictions improve?

On the same two populations there were five studies per endpoint per cancer, with 4,096 context patients and 512 others. Patients repeat across mechanisms. We used the same locked study model in every case. The table shows the percentage reduction in **squared error of the centered patient effects**, compared with assigning everyone a constant effect. It differs from the preceding diagnostic. Larger is better.

| Reader | Usual wording, binary / continuous / RMST | Prescribed wording removed, binary / continuous / RMST |
|---|---:|---:|
| Frequency and time distributions | 8.1 / 7.9 / 5.8 | 1.8 / 3.6 / 5.7 |
| Include co-occurrence distributions | 24.6 / 23.1 / 24.4 | 1.6 / 2.8 / 5.2 |
| Include co-occurrence, square weights | 22.2 / 23.1 / 19.8 | 0.4 / 1.2 / 3.3 |
| Existing reader | 41.1 / 47.8 / 43.0 | 10.0 / 14.7 / 19.7 |

The squared-weight version shows why evaluating only the available information can mislead. With usual wording its binary individual effect RMSE was 6.60 percentage points, versus 5.74 for the existing reader. The error in the average treatment effect was 2.27 versus 1.97 points, and the arm-mean RMSE was 12.36 versus 9.24. Predicted effects varied by 2.87 points compared with 7.02 for the simulated effects. The single new measurement yielded a 67% personalization gain. The kidney and performance status interaction yielded 1.5%, the timing interaction 0.1%, and the three-way interaction −1.6%. This is a failure to recover most interaction effects. See [the next experiment](pfn_estimator_correlated_2026-12-19.md) for a way to isolate lost information from difficulty combining the right measurements.

## Independently drawn trials in each auxiliary cohort

The [additional training experiment](../scripts/estimator_lab/population_trials.py) draws 1,024 distinct tasks per auxiliary cohort. The same trial number in two cohorts has a different mechanism. This changes which features receive supervision, because a finding observed only in one cancer can be common within its own cohort. All patients in each trial still contribute just one assigned treatment and one response.

We standardize responses with a separate random 5% sample from that population. A task with no response variation among normalization patients is discarded, leaving 1,017 to 1,024 tasks per site. There were 23,181 histories in 16 training cohorts after sampling and 5,787 in five validation cohorts. The resulting measurement model with squared weights and the [correlated shared directions](pfn_estimator_correlated_2026-12-19.md) reached mean clinical probe $R^2$ of .667 on disease-specific measurements and .633 on general measurements over the six development cohorts. The linear treatment-effect diagnostic was 25.3% for binary, 24.6% for continuous and 27.0% for RMST, still below the existing reader's 31.5%, 33.4% and 33.5%. The marginal-association version retained only 11.1%, 10.8% and 14.1%. These are development scores.

~~~bash
python -m scripts.estimator_lab.population_trials lab/chart_tasks/local.npz
python -m scripts.estimator_lab.utility_data lab/utility_local --trials lab/chart_tasks/local.npz
python -m scripts.estimator_lab.utility_train lab/neural/regional --data lab/utility_local
python -m scripts.estimator_lab.utility_train lab/neural/regionalMarginal --data lab/utility_local --target marginal
python -m scripts.estimator_lab.utility_read {0..5} --groups develop \
    --models regional regionalMarginal --shared lab/neural/dirTight/values --prefix p2 --power 2
python -m scripts.estimator_lab.neural_information lab/neural/regionalp2Diag {0..5} \
    --groups develop --models p2regional p2regionalMarginal --views learned_local learned_fusion
~~~

## Reproduction

Prepare the [unlabeled study vocabulary](pfn_estimator_similarity_2026-12-19.md), [reference table and extra trial tasks](pfn_estimator_end_to_end_2026-12-19.md), [chart moments](pfn_estimator_trial_reader_2026-12-19.md) for all auxiliary groups, and [shared directions](pfn_estimator_trial_axes_2026-12-19.md). Use new output directories.

~~~bash
python -m scripts.estimator_lab.chart_words --group auxiliary
python -m scripts.estimator_lab.chart_train lab/neural/all_triallinear --hidden 0
python -m scripts.estimator_lab.chart_read lab/neural/all_triallinear/best.pt \
    lab/neural/all_triallinear/values {0..20} --groups auxiliary --device cuda
python -m scripts.estimator_lab.utility_data lab/utility_paired
python -m scripts.estimator_lab.utility_train lab/neural/additive
python -m scripts.estimator_lab.utility_train lab/neural/marginal --target marginal
python -m scripts.estimator_lab.utility_train lab/neural/frequency --simple
python -m scripts.estimator_lab.utility_read 0 1
python -m scripts.estimator_lab.neural_information lab/neural/uCheck 0 1 \
    --models additive frequency marginal --views learned_local learned_fusion
for power in 2 4; do
    python -m scripts.estimator_lab.utility_read 0 1 --models additive frequency \
        --prefix p$power --power "$power"
    python -m scripts.estimator_lab.neural_information "lab/neural/p${power}read" 0 1 \
        --models "p${power}additive" "p${power}frequency" --views learned_local learned_fusion
done
for model in additive frequency p2additive; do
    base=lab/neural/$model
    python -m scripts.estimator_lab.neural_panel "$base/values" "$base/scores" \
        0 1 --views learned_fusion --reference
    python -m scripts.estimator_lab.neural_panel "$base/values" "$base/scores" \
        0 1 --views learned_fusion --reference --report "$base/first"
done
~~~
