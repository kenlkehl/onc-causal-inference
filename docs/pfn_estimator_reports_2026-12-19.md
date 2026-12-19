# Discovering an unspoken characteristic in clinical prose

Some circumstances are never named. For example, “Had to wait for a lift,” “Wants labs on visit days” and “Has to catch the last shuttle” can each be a weak clue about the same difficulty. Each can occur for unrelated reasons. Nothing tells this reader which statements belong together or which direction they point. It has to learn a measurement before it can estimate whether the circumstance matters for either treatment.

This is a controlled experiment with [written vignettes](../scripts/estimator_lab/vignettes.py). It tests learning measurements from recurring descriptions, writer habits, and new ways to convey the same observations. It does not establish the ability to read unrestricted clinical prose. The [reader for ordinary notes](pfn_estimator_note_reader_2026-12-18.md), [language variation](pfn_estimator_synonyms_2026-12-18.md) and [anonymous words in clinical histories](pfn_estimator_mixed_words_2026-12-19.md) examine other aspects of that question.

## The experiment

The [simulator](../scripts/estimator_lab/oblique.py) draws eight independent, unnamed, two-state circumstances per patient. Prevalence varies from 22% to 78%. Each circumstance can leave up to six different clues. Each clue can be missing or point either way. Reliability and the recording rate vary across studies. There are descriptions of ordinary activities, diet, transportation, social contact, sleep, dealing with prescriptions, use of a phone or portal, and using one's hands. Some combinations would make peculiar histories. Individual sentences and their alternatives are hand-written. The collection is deliberately artificial.

Each patient has three to five dated documents. We shuffle the statements across them. Nothing in the input identifies which statements belong to the same question, or which questions relate to the same latent circumstance. There is no topical heading. For example, the model never receives a variable called “transportation.” It can learn a value that measures a recurring pattern without learning its clinical name.

Each report has two possible ways to phrase it in the study. I vary how often a patient gets the same writing style. For a new patient, I can switch every sentence to a **third** wording that never occurred in the context, e.g. “I need to combine the draw with another visit.” All observations, absences and dates stay exactly the same. In a separate check I mix these documents into full synthetic oncology histories with the fixed findings summary removed.

Only dated text is used to learn the measurements. No therapeutic targets, true patient states, report identifiers, author labels, clinical definitions, mechanism choices or treatment data enter the reader. Optional language embeddings come from a generic frozen model. In the treatment experiment the downstream estimator receives the learned values, recorded treatments and factual outcomes. It has no key to the meaning of the values.

## Why a writer can look like a patient characteristic

Suppose $H$ is a collection of independent latent signs and $S$ is an independent writer style. For an indicator $X_j$ of a phrasing, consider

$$
P(X_j=1\mid H,S)=a_j(S) f_j(H).
$$

Here $a_j$ includes how likely a writer is to choose this wording and $f_j$ describes how likely the finding is. Two unrelated clinical observations can be strongly correlated in text if both phrasings are favored by the same writer. A model expected to discover traits from co-occurrence may discover the writer instead.

For distinct reports, assume conditional independence given $H,S$. Write $p_j(S)=E[X_j\mid S]$. Then for a positive denominator

$$
\frac{E[X_j X_k]}{E[p_j(S)p_k(S)]}-1
=\frac{\operatorname{Cov}(f_j(H), f_k(H))}{E[f_j(H)] E[f_k(H)]}.
$$

The nuisance selection factors cancel even when the two wordings have very different frequencies. This is an identity under a working model. We do not observe $S$. In practice, the [algorithm](../oci/estimator_lab/shared_language.py) estimates a broad component of the statement correlation matrix using directions with unusually large eigenvalues and many substantial loadings. This estimates the covariance term needed to form $E[p_j(S)p_k(S)]$. The adjustment is regularized, rescaled by the marginal Bernoulli standard deviations, and capped when pairs have little support. See the code for the thresholds. Real documentation can depend on patient condition. A broad direction may be clinically relevant. Adjusting for such a direction during feature learning can remove real evidence.

The reader learns from patterns across patients in three steps.

1. Find recurring short statements without case or formatting differences. Search for groups of possible alternative reports. Two statements that never occur in the same patient, despite many expected chances to meet, may be alternative answers to one question. Distinct topics that happen to exclude one another can fool this rule.
2. Estimate the adjusted association matrix between reports. Use shuffled columns to estimate chance variation and recover sparse directions as in the [word study](pfn_estimator_mixed_words_2026-12-19.md). For each candidate direction, ask how each possible answer is associated with answers to **other** questions. Pool answers to the same question that point the same way. This keeps the final probability fit from re-learning the dominant writing style inside a group.
3. Fit a two-state measurement model to the pooled observations. The state has arbitrary orientation. New patients with the same wording get a score from their report pattern. Optionally, a sentence encoder lets an unfamiliar statement supply fractional evidence for nearby alternatives, with some weight reserved for no match. A frozen embedding does not determine the patient characteristics by itself.

## What if the vocabularies never overlap?

When two subgroups use disjoint vocabularies there may be **no** patient who can establish a correspondence between two measurements. A likelihood based solely on word occurrence can be preserved by permuting and reversing the anonymous axes independently in the two subgroups, with the prevalences and observation rules transformed too. No amount of such data can pick the correct alignment in general.

An external sentence encoder supplies extra information. When a broad direction reveals two very different habits of documentation, the [optional alignment](../oci/estimator_lab/language_bridge.py) fits the measurement directions on each side. It compares both the overall subject matter of a direction and the difference between the phrases supporting its two ends, using the meanings of the phrases as represented by the embedding. It pairs directions, allows sign reversal, and retains unmatched directions separately up to the width limit. This assumes a shared language and comparable measurements across the two writing styles. It can fail with unrelated local codes, a different meaning for the same phrase, or a genuine difference in population. The procedure considers a single binary split. It has no guarantee of finding the correct number of reporting conventions.

## Measuring discovery

The evaluator uses the known measurement process to calculate $E[H\mid\text{observations}]$ for every patient. Each sign has different prevalence and clue reliabilities. When an observation is absent independently of the sign it contributes zero log likelihood ratio. We match feature axes to these conditional means using the context only. This privileged comparison is used for scoring alone. We measure squared correlation on 512 separate patients, counting missed axes as zero. A second score checks correlation with $H$ itself. Squared correlation measures information along a direction. It misses sign reversal and scale errors. We separately check orientation with the signed correlation fixed by the context and compare treatment predictions in outcome units.

Six populations informed the design, including choices about how to suppress the writing style and how strongly to match phrasings. Twelve further populations, each with 4,096 context patients, give the following **development** results. The same people appear under every writing condition. The disjoint-vocabulary adjustment was added after observing an initial failure in this setting. The texts are reused. This is a matched sensitivity analysis, with no claim to independent evaluation of new language.

| Writer consistency within each history | First estimate, familiar wording | Adjusted groups, familiar wording | Adjusted with language alignment, familiar wording | Same model, entirely new wording |
|---|---:|---:|---:|---:|
| 50% | .975 | .991 | .991 | .550 |
| 88% | .018 | .988 | .988 | .551 |
| 100% | .002 | .215 | .984 | .547 |

The first estimate applies the anonymous word method to whole statements. The alignment uses a local Qwen3-Embedding-0.6B sentence encoder with no clinical list or supplied explanation of an indicator. Under the 100% condition the signed correlation was .992 on familiar wording and .709 with the change. The difference between those columns matters more than a perfect score in the simpler writing conditions. Aligning two sets of phrases that each have thousands of patient records is easier than interpreting a new patient's description in isolation.

The measured information does not approach 99% of the patient's actual state. For example, at 88% writer consistency the .988 score compares with **.632 against the hidden state** under familiar wording and .353 under new wording. Also, with 1,280 context patients the aligned method averaged .895 and .490 against the conditional means at the same consistency. With disjoint vocabularies and 1,280 patients it averaged .791 and .430. These are large, deliberately repeated signals with substantial documentation.

### Can the procedure find the observations in a long chart?

For an additional challenge, insert all the statements in each patient's otherwise unrelated oncology history. The first check used 4,096 patients with synthetic ovarian cancer and 512 new patients. All 192 relevant context statements made the 1,536-statement vocabulary, yet the procedure recovered essentially none of the underlying measurements. A vocabulary check alone would have missed the failure.

The 192 statements formed 48 clean groups with four alternatives each. Most other statements had no alternative. I restricted the covariance calculation to statements with at least one apparent alternative in the context. The neural, lexical and document timing features continue to use the entire history. This retained 668 statements, including 476 from the original charts. The squared correlation with the best record-based estimates increased from .002 to .987. Requiring three alternatives counting the statement itself gave the same result on this cohort. I chose two, the weaker requirement, for the additional checks. This is model development on the first cohort. The use of recurring alternative reports is a substantive assumption.

## Reproduction

For use, see the [prediction guide](../scripts/estimator_lab/README.md). The main prediction option `--report-factors` looks for recurring alternatives and retains ordinary text features. `--report-encoder PATH` adds matching in language space and can be expensive on long histories. The separate `--word-factors` approach can group positive mentions even if no explicit alternatives are recorded. Both can learn aspects of documentation that have no connection to disease. These are optional development variants. The [independent comparison](pfn_estimator_confirmation_2026-12-18.md) uses its own declared information sets.

The following commands run from the research worktree. Use fresh output directories and the trained model. The two local sentence encoders are external. See [the wording study](pfn_estimator_synonyms_2026-12-18.md) for the larger model. For efficiency, frozen sentence embeddings can be cached by isolated text string. The cache contains no question grouping or patient assignment. The individual phrasing can map to an embedding even if never observed in context. Its presence cannot change how a context feature is learned.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.estimator_lab.prose_embeddings "$QWEN" lab/prose/small.npz
python -m scripts.estimator_lab.prose_embeddings "$QWEN8" lab/prose/large.npz
python -m scripts.estimator_lab.prose_dev lab/prose/tune0.csv 0 --models small --scales 5 10 16 25 50 --thresholds .2 .35 .55 .7
python -m scripts.estimator_lab.writing_dev lab/prose/adjust.csv 3 4 5 0
python -m scripts.estimator_lab.writing_pairs lab/prose/paired.csv {6..17} --models small
python -m scripts.estimator_lab.writing_pairs lab/prose/bridge.csv {6..17} --models small --styles 1 .97 --only --link
python -m scripts.estimator_lab.writing_pairs lab/prose/smaller.csv {6..17} --models small --n 1280 --link --only
python -m scripts.estimator_lab.report_inputs lab/release lab/report_whole 3 0 4 1 5 2 --whole --all-statements
python -m scripts.estimator_lab.report_inventory 3 0 4 1 5 2
python -m scripts.estimator_lab.reports_local 3
python -m scripts.estimator_lab.report_replay 3 0 4 1 5 2
python -m pytest -q tests/test_estimator_phrase_groups.py tests/test_estimator_narratives.py tests/test_estimator_reader.py
~~~

The replay step verifies that the context vocabulary reproduces the full reader output before selecting alternatives. The patient-level matrices, vocabulary and sentence vectors are private to the experiment.
