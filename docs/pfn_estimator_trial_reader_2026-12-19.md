# Learning a patient representation by predicting outcomes

A small [transformer trained to match patients](pfn_estimator_neural_reader_2026-12-19.md) learned to recognize separate notes from the same person. This did not ensure that its representation captured clinical characteristics needed to estimate treatment differences. The next experiment gives a text model many trial outcomes to predict. It sees no names or values for clinical factors and no clinical rules. All data here are synthetic.

The question is what a model can learn from **observed responses** when a simulation can provide randomized studies, in addition to unlabelled text. A related line of work uses supervision for treatment and outcome prediction to learn representations for adjustment in observational text data ([Veitch, Sridhar and Blei](https://proceedings.mlr.press/v124/veitch20a.html)). We additionally want to preserve the information that makes treatment differences vary across patients. A prognostic or assignment predictor alone can discard that information. For instance, when treatment is randomized and $\mu_1(x)=.5+f(x), \mu_0(x)=.5-f(x)$ the assignment probability and pooled outcome risk can both be constant, even when individual differences are large.

## What is simulated

Use the same auxiliary cancer families as for language pretraining. A [separate simulator](../scripts/estimator_lab/chart_trials.py) works with the hidden patient records. Each of 384 distinct trials draws new functions for prognosis and treatment effect. Terms use one, two or three inputs, may have nonlinear transformations and are added with independent weights. The study can have a zero treatment effect, a common treatment coefficient, or a varying coefficient with scale drawn over a range. A common coefficient on the response link can still imply a varying difference between the two arms. These choices are a training distribution. They cannot span every clinical explanation.

For each synthetic person in each study, flip one fair treatment coin. Draw a single response conditional on that assignment. Endpoints include a binary event, a continuous measurement with Gaussian or heavy-tailed error, and time alive up to a horizon with complete follow-up. Event time shapes can vary by treatment. The clinical table stays on the simulation side. The file passed to fitting contains just the matrices of realized assignments and outcomes and a row-order digest. In particular, the estimator never receives clinical roles, the feature set defining a study, its parameters, a pair of potential outcomes, a true individual contrast or a solution to a causal task.

All 384 tasks share the underlying synthetic people. These should be viewed as repeated tasks on one set of records. They do not multiply the independent patient count by 384. This design supplies much richer supervision than a single clinical study, and could reward features repeatedly used by this simulator. No re-randomization is used on a study presented at prediction time.

## What is fitted

The [history input](../scripts/estimator_lab/chart_words.py) is a vector of counts for every byte-pair token in a patient's notes and optionally the mean of log(1 + days before treatment) for its occurrences. The model takes the log of one plus each count. It uses every available document. It has no access to labels of document type or clinical variables. A continuous time average is a limited description of sequence. It loses order, detailed trajectories, the context of a number and whether a mention was negated. A token unseen in the auxiliary vocabulary is represented by shorter sequences.

Within each auxiliary cohort, reserve 5% of complete patient rows as a reference for the location and scale of each endpoint, 10% for validation, and 85% for training. All randomized outcomes for one person stay on the same side. The training code computes feature means and variances only over the training rows and uses them unchanged for other patients. The byte vocabulary was previously fitted on 32 histories from each auxiliary cohort, which can overlap the reference and validation partitions. The six development and six confirmatory cancers are absent from auxiliary training.

Let $Y$ be the standardized factual response, $A$ the randomized assignment and $M,D$ the conditional midpoint and contrast of the two potential arm means in these units. The working labels

$$
Z_M=Y,\qquad Z_D=2(2A-1)Y
$$

have expectations $M,D$ given the patient covariates, trial and independent endpoint normalization. A square-error objective against these labels therefore differs from mean squared estimation error by an additive constant in expectation. For each study the [network](../oci/note_learning/response.py) predicts both quantities from the same patient vector. It minimizes

$$
\hat M^2-2\hat M Z_M + 0.5(\hat D^2 -2\hat D Z_D).
$$

The subtraction of label-only terms reduces the numerical scale of the validation criterion. A negative value is possible and means improvement on the zero predictor. This training loss can emphasize contrasts even when pooled outcome means are easier to learn. The contrast signal is noisy. The method would need modification for observational treatment assignment or informative censoring in these auxiliary tasks.

At each update, independently drop token coordinates with probability .24, applying the same mask to occurrence and time inputs. Use no dropout in validation or inference. Fit for 28 epochs and select the checkpoint with lowest validation loss. Keep only the patient encoder, its input normalization and a tokenizer digest. All 384 response heads are discarded. The encoder supplies 128 numbers per new patient. The [separate treatment estimator](../research_models/study_effects/README.md) fits the new study's treatment and outcome relationships from its context patients.

## First results

The pilot used 23,488 auxiliary histories over 15 cohorts. It reserved 1,175 people for endpoint normalization and 2,349 for validation, leaving 19,964 for fitting. The patient vector has a single hidden layer with 256 coordinates in the default model. A second model has a linear projection followed by normalization. A third uses a hidden layer and omits time. All three selected epoch three. Training error continued to improve while validation got much worse. In the default model the validation criterion for treatment differences was −.078 at epoch three. The divergence of training and validation shows why selecting a late checkpoint on training loss would be unsafe.

The table uses the [post-training population diagnostic](pfn_estimator_information_2026-12-19.md) on breast and liver cancer development cohorts. It quantifies linearly recoverable variation in patient benefit, **not** estimated treatment benefits from the observed study. The first two columns give the mean predictive R² of supervised probes on named measurements.

| Reading condition | Model | Disease findings | Shared fields | Binary | Continuous | RMST |
|---|---|---:|---:|---:|---:|---:|
| Usual wording | Hidden layer | .042 | .442 | 7.6% | 9.7% | 9.9% |
| Usual wording | Linear projection | .101 | .465 | 10.0% | 9.6% | 10.7% |
| Usual wording | No times | .053 | .444 | 7.5% | 8.8% | 9.4% |
| Usual wording | Existing reader | .781 | .642 | 34.0% | 37.5% | 37.7% |
| Indirect clues | Hidden layer | .018 | .437 | 8.3% | 10.3% | 10.3% |
| Indirect clues | Linear projection | .048 | .459 | 10.3% | 10.2% | 11.1% |
| Indirect clues | No times | .024 | .440 | 7.7% | 9.2% | 9.3% |
| Indirect clues | Existing reader | .088 | .642 | 9.8% | 10.9% | 14.6% |

The pilot showed better transfer on shared traits than on new disease findings. Removing the explicitly required wording made far less difference for the task-trained model than for the existing reader. That stability largely reflects poor use of the new clinical terms even where the terms were readily available. Comparable values on a poorly performing subset are weak evidence for a replacement.

## Reproduction

Follow the [tokenization instructions](pfn_estimator_neural_reader_2026-12-19.md) first. Use a new run directory. For the pilot, `indices` selects the 15 cohorts for which all histories were tokenized at the time of training. The full version uses every eligible auxiliary cohort.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m scripts.estimator_lab.chart_trials lab/chart_tasks/facts.npz
indices=(0 1 2 3 4 5 6 7 8 10 11 12 13 16 17)
python -m scripts.estimator_lab.chart_words "${indices[@]}"
for group in develop indirect; do
    python -m scripts.estimator_lab.chart_words 0 1 --group "$group"
done
for model in trial triallinear trialcount; do
    flags=()
    if [[ $model == triallinear ]]; then flags=(--hidden 0); fi
    if [[ $model == trialcount ]]; then flags=(--features 1); fi
    loc=lab/neural/$model
    python -m scripts.estimator_lab.chart_train "$loc" "${flags[@]}" --indices "${indices[@]}"
    python -m scripts.estimator_lab.chart_read "$loc/best.pt" "$loc/values" 0 1 --device cuda
done
python -m scripts.estimator_lab.neural_information lab/neural/trial_info 0 1 \
    --models trial triallinear trialcount --views learned_response
~~~

The [information diagnostic](pfn_estimator_information_2026-12-19.md) uses simulated truth strictly for measurement. A representation can keep a great deal of information that an estimator with a few thousand noisy observed responses cannot exploit.
