# Learning groups of related statements without clinical labels

This experiment asks whether a model can discover a useful feature even when different patients' notes describe it in different ways. No clinician supplies a feature name, example phrase for a disease, or instruction about which measurement matters for treatment. The reader gets dated text. A language model supplies general information about English. The patients in the study supply evidence about how terms are used together.

## The idea

Suppose some notes say “signal detected” and another source says “the marker was found.” If both phrases occur in many of the same patients, and both exclude the same third set of phrases, that is evidence that they can describe the same underlying feature. A phrase can mark a different state of that feature if it has a similar meaning but almost never appears in the same patient. The state labels can be exchanged. The outcome model learns the direction of any relationship afterward.

The [reader](../oci/estimator_lab/group_words.py) starts with statements enriched in the context population relative to other studies. It uses embeddings to propose statements about similar topics. For every pair, compare the number of patients with both statements with the number expected under independent usage. Mark pairs that rarely occur together despite enough opportunities. Look for groups with shared exclusions and similar meanings. Each group has up to 16 phrases. The study supplies all co-occurrence counts and the selection of phrase groups. A new patient has no influence on this fit.

### Why the negative evidence is useful

Imagine one group with two states and several ways of expressing each. Suppose that all statements on opposite sides exclude each other and statements on the same side do not. Write $s$ for a vector of $m$ positive signs and $k$ negative signs, and $D$ for the matrix whose entry is one if two phrases exclude each other. Then

$$
 D=\tfrac12(\mathbf{1}\mathbf{1}^{\mathsf T}-ss^{\mathsf T}),\qquad
 -H D H=\tfrac12(Hs)(Hs)^{\mathsf T},\qquad
 H=I-\mathbf{1}\mathbf{1}^{\mathsf T}/(m+k).
$$

The centered matrix has one positive eigenvalue $2mk/(m+k)$. The signs of its leading eigenvector recover the two states up to sign. If a perturbation has operator norm at most $\epsilon$, the squared sine of the angle between the leading direction and the correct one is at most $2\epsilon$ divided by the eigenvalue. To see this, evaluate the noisy matrix at the correct direction and its own maximizer. The maximum can lose at most $\epsilon$ from the true eigenvalue and gain at most $\epsilon$ from the noise. Recovery becomes fragile when few phrases express one of the states.

With one mention per patient, every distinct phrase in the group may exclude every other. Now $D=\mathbf{1}\mathbf{1}^{\mathsf T}-I$ and $-HDH=H$. Each centered direction fits equally well. No unique state separation follows. This is why the reader also uses a learned generic English affirmation direction. When the leading eigenvalue has little separation from the others, this language signal supplies more of the orientation. With only two phrases the implementation uses language alone.

For a new statement the reader combines its generic polarity and the signs of similar phrases in each group. It discounts weak matches. Repeated mentions contribute to a weighted average. The 24 features are chosen to balance relevance, variation and redundancy. The neural encoder, which learns numeric and text patterns, and the learned visit features remain available.

This derivation concerns ideal groups. The procedure must also find the right groups. Two statements can exclude each other because of age, clinical service or competing workflows. A single patient can have conflicting reports or a genuine change in condition. This method can treat such changes as noise. No part of the argument guarantees that a recovered direction is a confounder or a treatment modifier.

## What the features preserved

I used the same 24 evaluation measurements and synthetic histories as the [wording experiment](pfn_estimator_language_2026-12-18.md). Each column is mean out-of-patient $R^2$ for predicting these measurements from 24 anonymous features. An evaluation-only regression sees the target measurement in 4,096 patients and predicts it in 512 others. Both stages of the treatment estimator are blind to this diagnostic regression. Each of three cancer cohorts contributes eight measurements.

| Sentence encoder and method | Repeated varied descriptions | One mention | Different wording in new patients |
|---|---:|---:|---:|
| 0.6B individual prototypes | .684 | .637 | .430 |
| 8B individual prototypes | .769 | .716 | .586 |
| 0.6B learned groups | .793 | .748 | .526 |
| 8B learned groups | **.834** | **.793** | **.641** |

Larger language representations and evidence about how phrases co-occur each helped in this experiment. At the smaller scale and the same group settings, relying exclusively on the language direction gave .739, .716 and .508. Relying more heavily on the fitted group signs gave .752, .716 and .419. Those comparisons are exploratory. I also varied the thresholds, the number of features and the generic English prompts. The individual prototypes use a similarity threshold of .34 and the groups use .56 with mixing weight .55 in the comparison. At threshold .46, individual small-encoder prototypes improved to .476 under the wording change.

The histories are synthetic, some source statements were required by the chart generator, and the replacement phrases were written for this project. These numbers describe what an evaluator could read from these features. The translation into estimated patient benefit is a separate empirical question.

## Reproduction and use

The reader accepts a local copy of [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) or [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B). The larger model used revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`. It requires more memory and time. The two encoders are alternatives. Neither set of language weights is in the model directory. The [inference example](../scripts/estimator_lab/README.md) accepts `--language-model PATH --group-phrases` for this option.

First create the sentence corpus and small embeddings as in the [wording experiment](pfn_estimator_language_2026-12-18.md). The larger embedding pass uses the same strings and order. Use fresh directories. Keep patient-level material private.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.estimator_lab.enlarge lab/q8dev "$QWEN8" --batch 48
python -m scripts.estimator_lab.meaning_probe 0 --width 24 --thresholds .26 .34 .42 .46 .5 .56 .62 --methods direction --out lab/biggerZ --source lab/q8dev
python -m scripts.estimator_lab.dialect_probe lab/d3 --mix .5 1 --thresholds .42 .5 .56 .62
python -m scripts.estimator_lab.dialect_probe lab/sg1 --groups --thresholds .44 .56 --mix .0 .55 1
python -m scripts.estimator_lab.dialect_probe lab/sg8 --groups --thresholds .56 .62 .68 --mix .55 --source lab/q8dev
python -m scripts.estimator_lab.banks 0 --broad --panel dialog --blocks 9 --parts 1
python -m pytest -q tests/test_estimator_group_words.py tests/test_estimator_observation.py
~~~
