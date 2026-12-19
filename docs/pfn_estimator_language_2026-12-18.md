# Learning to read a finding that was never named

December 18, 2026 · Development experiments · Synthetic notes

A useful clinical feature is a quantity that a downstream predictor can recover consistently across patients. It might live in one column, a direction across dozens of columns, or a nonlinear function of a whole history. No clinical name is required. A practically useful direction should survive changes of wording, measurement noise, and changes in who documents the finding.

## Why the first reading experiment was too easy

A pair of words with complementary frequencies can be very informative. In six previously unseen development cancers, 45 of 48 new disease measurements were recoverable at $R^2>0.9$ from a short set of word contrasts learned in that study. The initial frozen encoder alone reached that threshold on none. These measurements had no role in encoder training.

The synthetic corpus requires the report writer to include specific phrases, often verbatim. It can add a findings summary. The unstructured text consequently has some properties of a table. Switching between the two language models that wrote the charts leaves much of this shortcut intact. Removing the summary reduced mean $R^2$ from about 0.95 to 0.87. Keeping only a random quarter of the remaining notes reduced it to about 0.13. These experiments diagnose what information the representation preserves. They do not measure the accuracy of causal estimates.

A separate stress test uses 24 binary measurements across three of the six development cancers. For **evaluation only**, I wrote five alternative descriptions for each side of each finding. The script removes the findings summary, then replaces only phrases actually present in a chart. It never fills in an omitted fact from the patient table. Under the wording shift, the first three descriptions appear among context patients, the last two among queries. The same source patients appear in the other conditions. Such rewrites need not span genuine clinical language, and their fidelity has no independent clinician adjudication.

## What the optional reader learns

1. Count words and word pairs within each context patient's chart. Promote expressions enriched relative to a background of histories from other diseases. Select short recurring statements from the context. The neural reader for generic and numeric observations still operates on the full text.
2. Use a [frozen general sentence encoder](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) to represent each distinct statement. Each frequently occurring statement defines a candidate neighborhood. Nearby embeddings contribute to the same candidate even when the strings differ. Only context statistics determine the candidate list and its origin in embedding space.
3. Supply a general prior about English. Train a small regression on opposing generic sentences such as “a change was detected” and “a change was not detected.” This introduces polarity information. It supplies no cancer name, treatment, clinical concept list or patient label. The language model itself has learned from external text.
4. Average the signed evidence in each word neighborhood for each patient. Center on context patients with evidence. When there is no evidence, the feature takes the context mean. This convention keeps an omitted finding distinct from a stated negative. It may still be biased if the pattern of documentation itself carries information.
5. Keep directions that vary across patients, are well represented in the study, and have little redundancy with earlier directions. Freeze these choices when scoring a new patient. The procedure does not use treatment or response to choose the clinical features.

The default word-pair alternative works without an external language model. It estimates opposing groups from near mutual exclusion and treats absence of both groups as uncertainty. The semantic variant is a separate input choice. Neither can guarantee that a detected statement is true, current, about this patient, or clinically consequential.

## What survived the wording change

Mean out-of-patient $R^2$ across the same 24 findings. All rows have 24 input features. The semantic rows use the same neighborhood threshold of 0.34.

| Representation | Repeated paraphrases | One mention | New wording for queries |
|---|---:|---:|---:|
| Word contrasts | 0.17 | 0.13 | 0.01 |
| Sentence similarity alone | 0.13 | 0.11 | 0.01 |
| Sentence similarity and generic affirmation | 0.68 | 0.64 | 0.43 |

The readout is a diagnostic ridge regression. It sees the finding on 4,096 context patients and predicts it in 512 disjoint patients in the same cancer cohort. Only this diagnostic sees those labels. The fitted regression is discarded. In treatment prediction **no such step takes place**. A feature may be linearly recoverable yet hard to learn from noisy treatment responses. The language variants, number of dimensions and thresholds were explored on development data. Values above are descriptive.

## Why the polarity prior can help

Consider a single unknown binary condition. Suppose all affirmative expressions are equally likely given the positive state and all negative expressions equally likely given the negative state. With balanced classes and the same number of expressions on each side, exactly one randomly chosen expression per chart is uniform over all expressions. The distribution of text alone is identical for every balanced grouping. Recognition of the topic is insufficient to recover which descriptions agree.

Now suppose some charts have independent repeat mentions of a stable condition, each with a newly sampled expression. An edge joins two expressions when at least one chart contains both. Opposite states can never share an edge in this idealization. If each permitted pair co-occurs with probability at least $p_*$ in any one chart, then after $n$ independent charts the probability of missing any permitted edge is at most

$$
\binom{K}{2}(1-p_*)^n \leq \binom{K}{2}\exp(-n p_*).
$$

Here $K$ is the total number of expressions. With enough repeated evidence, the connected components recover the groups up to a sign. An English language prior gives a different source of grouping information and can extend to an expression never seen in the study. Correlated copying, obsolete assessments, uncertainty and genuinely changing status can all break this simple argument. The bound is an illustration of identifiability under stated assumptions. It is not a performance bound on the implemented reader.

## Reproduction

Use the auxiliary and development split in [the feature learning protocol](pfn_estimator_feature_learning_2026-12-18.md). The source directory for the wording stress refers to the unsealed training records only. Keep the text, embeddings and any per-patient data in a local research directory. The general language model was used at revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3. The original development embedding pass batched strings for efficiency. The inference adapter uses fixed buckets and fits context features before embedding new text.

```bash
python -m scripts.estimator_lab.discovery_inputs -1
python -m scripts.estimator_lab.discovery_inputs 0
python -m scripts.estimator_lab.coverage 0 --run "$CORPUS/run.json"
python -m scripts.estimator_lab.language_shift 0 --design "$CORPUS/cohorts"
python -m scripts.estimator_lab.clause_inputs 0 --design "$CORPUS/cohorts"
python -m scripts.estimator_lab.clause_inputs --model "$QWEN"
python -m scripts.estimator_lab.language_cues "$QWEN" lab/clauses/polarity.npy
python -m scripts.estimator_lab.meaning_probe 0 --width 24 --thresholds .34 .48 --out lab/meaning24
python -m scripts.estimator_lab.shifted_notes 0 --design "$CORPUS/cohorts"
```
