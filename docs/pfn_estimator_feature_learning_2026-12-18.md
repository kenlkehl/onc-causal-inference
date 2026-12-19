# How to reproduce the feature-discovery experiments

These are research experiments on **synthetic** pretreatment histories from the training partition of Stream C. The scripts do not read the sealed test set. Results on different simulated outcomes for one patient are dependent.

## Two stages of learning

A clinical encoder maps each chart to a short vector. The causal estimator receives these vectors, optional structured covariates, and observed treatments and outcomes for a study. For new patients, only their pretreatment data enter prediction. The same encoder can be used for studies with different endpoints or causal mechanisms.

The inputs to the text encoders are dates and note content. One family pools frozen TinyOncBERT note vectors through learned date-dependent attention. A second family reads the strings themselves. It learns a vocabulary of recurring words, word pairs, introductory phrases and numeric contexts on auxiliary cohorts. For example, a repeated token sequence adjacent to a number can become a measurement channel regardless of its clinical name. The program summarizes occurrences, recency, values and changes. A neural network or a projection learned from independent note subsets combines the channels. This preprocessing is a modeling choice. Losing units, negation, rare wording or temporal detail can hurt. The statistical discovery of an axis does not establish its clinical meaning.

Training objectives are separate experimental conditions.

* In a self-supervised experiment the model matches disjoint note sets, reconstructs one from another, or maximizes correlation across views. Matching may reward shared wording, style or other irrelevant facts.
* In a second experiment each auxiliary chart has a single study, assignment and outcome. The model learns to predict the observed assignment and the observed outcome conditional on that assignment. Reconstruction can be included.
* A simulation with many outcomes gives the same auxiliary chart 256 different clinical questions. Each question has one observed treatment and one realized response. This is richer supervision than ordinary data provide. The simulator constructs the questions from a broad pool of recorded variables. The fitted model gets no list of those variables, roles, coefficients, counterfactual means or indicator of which variables matter. It can learn the simulator's recurring traits. Its accuracy need not carry over to other traits or other documentation.
* The separate measurement proxy in `concepts.py` uses the names and values of documented fields as targets. It is a diagnostic comparison and cannot supply features to the main approach.

We also learn axes within a distributed representation. Each word context, or each factual auxiliary task, defines a different pattern of associations with the encoder outputs. If a small set of latent traits drives each pattern, the resulting matrix can identify combinations of encoder outputs corresponding to those traits. This assumes the same traits recur across records. Neither independence of patients' clinical traits nor a fixed list of which clinical traits matter is required by this argument. [The calculation](pfn_estimator_bounds_2026-12-18.md) illustrates a case in which auxiliary information can change the statistical limit.

## Separation and data preparation

The default commands run from the repository root. Set up the existing synthetic mixed-writer chart cache first. Link its root as `lab/rich_arrays` and its source `cohorts` directory as `lab/text`. This code expects the manifest, patient index, cohort index, note embeddings, note offsets, note days, note timeline metadata, structured summaries and documented fields from that same training partition. Only the simulator and diagnostic scripts read documented variables. Use a local directory for research outputs.

The split in `scripts/estimator_lab/history.py` removes *all* auxiliary training cohorts sharing a cancer with one of the twelve reserved cohorts. Six cohorts support model selection and six are for one later check after freezing. None are the repository's sealed benchmark. No statistics are fitted on the last six. Encoding a record with frozen weights and predetermined transformations does not require a fitted distribution from the new site.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p lab/history
python -m scripts.estimator_lab.history lab/rich_arrays lab/history
python -m scripts.estimator_lab.training_histories lab/rich_arrays lab/history/observed.npz
python -m scripts.estimator_lab.training_histories lab/rich_arrays lab/history/single.npz --count 32 --single
python -m scripts.estimator_lab.text_inputs -1
python -m scripts.estimator_lab.text_inputs 0 --parts 1
```

A fit using the same labels and no prespecified variables can then be reproduced with these commands. GPU fits use a small memory cap by default so they can share an otherwise available research accelerator. Pass `--device cpu` for CPU runs.

```bash
python -m scripts.estimator_lab.pretrain lab/history/ssl --epochs 24
python -m scripts.estimator_lab.pretrain lab/history/aux --epochs 30 --ssl 0 --studies lab/history/observed.npz
python -m scripts.estimator_lab.pretrain lab/history/joint --epochs 24 --ssl .02 --studies lab/history/observed.npz
python -m scripts.estimator_lab.match lab/retrieval.json lab/history/ssl.pt lab/history/aux.pt
python -m scripts.estimator_lab.train_text lab/history/lex_ssl --ssl .25 --reconstruct 1 --epochs 24
python -m scripts.estimator_lab.train_text lab/history/lex_aux --epochs 20 --studies lab/history/observed.npz
python -m scripts.estimator_lab.train_text lab/history/lex_joint --epochs 18 --ssl .005 --reconstruct .05 --studies lab/history/observed.npz
python -m scripts.estimator_lab.directions lex_aux lex_ssl lex_joint --use-tasks lex_aux lex_joint --studies lab/history/observed.npz
python -m scripts.estimator_lab.train_text lab/history/raw64 --dim 64 --hidden 192 --studies lab/history/observed.npz
python -m scripts.estimator_lab.train_text lab/history/pure64ssl --dim 64 --hidden 192 --reconstruct 1 --dropout .12
python -m scripts.estimator_lab.train_text lab/history/single64 --dim 64 --hidden 192 --reconstruct 1 --dropout .2 --studies lab/history/single.npz --supervision .3
python -m scripts.estimator_lab.directions raw64 pure64ssl --use-tasks raw64 --studies lab/history/observed.npz --metrics logcosh fourth
python -m scripts.estimator_lab.directions single64 --metrics logcosh
python -m scripts.estimator_lab.repeat --ridge .12 1.2 --dims 64 96
```

The numerical implementation, kernel, batching and device can cause small differences. Save original weights and results for exact traceability. The transformation in `directions` uses auxiliary patient pairs of a frozen representation and a training measurement. The self-supervised conditions use word measurements only. The disjoint task experiment in `transfer` generates new people for every simulated study and passes only cross-covariances between inputs and factual responses to the algorithm.

## Running development comparisons

The network that combines the causal estimators trains on separate simulated contexts. In each such simulation the context can be observational. Its additional sample has independent fair random treatment and one observed response per patient. These randomized outcomes allow estimating differences in mean squared error for competing predictions without revealing the true effects.

```bash
python -m scripts.estimator_lab.factual 0 --parts 1 --batch 16 --count 12288 --out lab/factual
python -m scripts.estimator_lab.fit lab/factual lab/mix_4096.npz --count 4096
python -m scripts.estimator_lab.banks 0 --parts 1 --panel notes_discovery --blocks 6
python -m scripts.estimator_lab.banks --panel notes_discovery --blocks 6 --weights lab/mix_4096.npz --out lab/discovery_results
python -m scripts.estimator_lab.transfer 0 --parts 1 --count 120
python -m scripts.estimator_lab.transfer 0 --parts 1 --count 160 --tag refined --out lab/refined
```

The development comparison uses 4,096 context patients and 512 new patients per case. Six synthetic cancer cohorts each receive five mechanisms for each endpoint. Multiple representations use the same patients and labels. Use the diagnostics in `validate_representations.py` only to ask which attributes remain readable. They fit probes on a subset of development records and score different records from the same cohort. They must never supply predictions to the encoder or the causal estimator.
