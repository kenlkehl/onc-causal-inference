# Learning how to compare charts from an unfamiliar study

A predictor trained on old studies can lose a new disease-specific term before the causal estimator sees it. To recognize new clinical information, a reader might learn a more portable skill. Given how an unfamiliar expression is used across an entire study, how informative are its mentions, timing or frequency likely to be?

This experiment learns a function to answer that question across synthetic cohorts. At deployment it needs the trained weights, a subword tokenizer and the new study's pretreatment records. It requires no background library of patient notes, clinical terminology, feature values, treatment assignments or outcomes to build its representation. The later treatment estimator still requires assignments and outcomes in the context.

## Why this can be trained with observed responses

Imagine two people in a simulated trial. Each receives one treatment by a fair coin and we observe one response. For each trial $k$, let $Y_{ik}$ be the factual response of person $i$, standardized using independent reference patients. Let $S_{ik}=2A_{ik}-1$ code the assigned arm. Write $M_{ik}$ for the midpoint and $D_{ik}$ for the difference in conditional arm means on that same scale. Consider the pairwise similarity

$$
G_{ij}=\frac1K\sum_{k=1}^K Y_{ik}Y_{jk}(1+S_{ik}S_{jk}).
$$

For distinct patients whose assignments and outcomes are independent conditional on their individual information and the trial, the expectation is

$$
E[G_{ij}] = \frac1K\sum_k\left(M_{ik}M_{jk}+\tfrac14D_{ik}D_{jk}\right).
$$

In fact $E[Y]=M$ and $E[SY]=D/2$. Each trial contributes twice the product of two observed responses when the patients received the same treatment and zero otherwise. This estimates a similarity of the **two expected arm responses** across tasks, without observing any person's counterfactual. For the diagonal, $Y_{ik}^2$ contains noise variance. We exclude it.

Let $G$ first have a zero diagonal. Write $r_i$ for the sum in row $i$. Replace each off-diagonal entry by

$$
G_{ij}-\frac{r_i+r_j}{n-2}+\frac{\sum_l r_l}{(n-1)(n-2)}
$$

and keep the diagonal at zero. This is [U-centering, equation 3.1 of Székely and Rizzo](https://arxiv.org/pdf/1310.2926). It removes additive patient and trial offsets from the off-diagonal matrix. Apply the same operation to the Gram matrix of the model's chart vectors. Maximize their normalized inner product, a variant of [centered kernel alignment](https://proceedings.mlr.press/v97/kornblith19a.html). The expected similarity calculation is exact before normalization. A noisy normalized training score is neither unbiased for population alignment nor a measure of CATE accuracy. In particular, similarities in prognosis can dominate the loss, and the auxiliary trials still determine which information it rewards.

## What the network sees

* Learn [subwords](../oci/note_learning/segments.py) from each study's context documents. The second vocabulary consists of sequences of subwords from a globally learned vocabulary. It can learn new expressions spanning several ordinary words.
* For each local unit and patient, record the log of one plus the number of occurrences, whether it appeared, and the average log of one plus the age in days of notes containing it, weighted by the number of occurrences. For absences use zero for the centered age contribution. The time summary cannot resolve two events at different dates with the same average age.
* The [network](../oci/note_learning/similarity.py) is shared across all units and cohorts. It sees histograms of how often the unit occurs in the current study, its ages when present, and how many global subwords constitute it. Each histogram has 24 bins. The principal model does not see which subwords they are. A second version also has an embedding of the constituent subword IDs. The comparison tests the value of sharing information about a term across cancers.
* The network returns a relative weight and a direction in the space of the three standardized measurements for each unit. The chart vector has one coordinate per unit. The similarity is the dot product of those vectors. Both the weights and the representation of each unit respond to the study population. This step never examines a study's treatment or outcome.
* Learn the first 128 principal components from the context vectors, then whiten and rotate those coordinates using the context alone. The [fitted space](../oci/note_learning/study_space.py) transforms new patients independently. Test both rotations and, separately, add 48 shared [sequence directions](pfn_estimator_trial_axes_2026-12-19.md).

The inputs impose broad statistical assumptions. Two expressions with the same pattern of use can have opposite clinical relevance. The local reader can assign them similar importance. Long-distance negation, scattered dates and rare measurements are still difficult. The model can learn what kinds of usage are predictive, without having any particular clinical vocabulary. This is only one way of learning from unstructured records.

## Design

Train with the same 1,536 additional randomized tasks used to estimate cross-trial directions. Each mini-batch samples a training population uniformly and then 192 distinct patients. Normalize endpoints on a separate 5% of the training population, excluded from all fitting batches. The vocabulary and histogram of mentions can use their **unlabelled** records. Use up to 4,096 patients per auxiliary cohort. Train on the 16 cohorts of bile duct, colon, esophageal cancer and myeloma. The five pancreatic cohorts select the checkpoint by average alignment. The global tokenizer has seen some of these patients' text. The six development cancers used for assessment remain entirely outside this fitting process. The transfer test measures the alignment objective, retention of shared and specific measurements, and actual treatment predictions separately.

## Results on the first two development cancers

The checkpoint with no term identities raised mean held pancreatic alignment from .235 to .430. Allowing embeddings of the learned subwords raised it to .511. Both variants concentrated on information shared across diseases. With the ordinary histories, the version with identities combined with the shared temporal directions had mean held-patient $R^2$ of .711 for general measurements but .122 for cancer-specific measurements. The corresponding results after deletion of prescribed phrases were .707 and −.018.

The [prediction experiment](pfn_estimator_end_to_end_2026-12-19.md) reports the matched comparison with directly optimizing held response accuracy. A separate [study of incremental information](pfn_estimator_additional_2026-12-19.md) uses the same patient populations.

## Reproduction

Prepare dated records and the second randomized task panel using the [sequence](pfn_estimator_sequence_2026-12-19.md) and [trial orientation](pfn_estimator_trial_axes_2026-12-19.md) instructions. Run the commands in this order with an unused output directory. Here the shared branch is the sequence model trained on within-arm variation.

~~~bash
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.estimator_lab.study_language
python -m scripts.estimator_lab.study_language 0 1 --groups develop indirect
for model in metric metricID; do
    flags=()
    if [[ "$model" == metricID ]]; then flags=(--identity); fi
    loc=lab/neural/$model
    python -m scripts.estimator_lab.fit_similarity "$loc" "${flags[@]}"
    python -m scripts.estimator_lab.read_similarity "$loc/best.pt" "$loc/values" 0 1 \
        --shared lab/neural/axesrelative/values
    python -m scripts.estimator_lab.neural_information "${loc}_check" 0 1 --models "$model" \
        --views learned_similarity learned_plain learned_shared
done
~~~

[Tests](../tests/test_estimator_similarity.py) verify the similarity calculation averaging over every assignment for four people, its invariance to row and column offsets and diagonal changes, and independence of predictions from other query histories.
