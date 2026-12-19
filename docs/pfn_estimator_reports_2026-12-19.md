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

The same measurement comparison over all six development cohorts gave .986 to .999 with the alternative restriction, .003 to .007 from the default reader alone, and essentially zero for the restricted reader when we rewrote every observation. The lower numbers concern the eight circumstances inserted into the history. The default reader was developed to extract evidence in the underlying oncology history. It can be useful for other tasks in the same chart.

### What if the chart contains hundreds of unrelated sentences?

The [separate fragment experiment](pfn_estimator_fragments_2026-12-19.md) tests wording around a recurring observation. A different problem arises if an entirely new description appears beside hundreds of other statements. A language model can match enough of them by accident to distort even a good measurement.

Among the six oncology cohorts the median patient had 721 to 818 distinct short statements. We used all of them. The clinical history was fixed for each pair of query patients, and we changed how the inserted observations were described. Across these tests the **context scores** use the exact recurring statements. For a **new patient**, we allow soft matches for unfamiliar statements, using the frozen language model. The procedure is deliberately asymmetric. It is much cheaper than embedding every statement from the training study. This creates an additional risk of a shift in measurement between context and query.

We tried four restrictions on a match. Only the eight nearest proposals compete for a new statement. A statement can be unrelated to every proposal. If a question already has a literal answer, the soft procedure cannot add an alternative to that group. For the remaining questions total presence is capped at one. The categorical grouping is estimated from context, and can be wrong. On the first development cohort, even the answer restriction and group cap alone improved the familiar score from .816 to .976 at the ordinary similarity setting.

We also tested whether neighboring statements in the same document helped. Let $D$ be the number of documents in the context, $C_j$ the number containing phrase $j$, and $C_{jk}$ the number containing both phrases. Store this affinity for distinct phrases and zero for identical ones.

$$
 B_{jk}=\operatorname{clip}\left(\log\frac{12+C_{jk}}{12+C_j C_k/D},-\log 6,\log 6\right).
$$

For a new clause $s$ the initial match score for a proposed phrase $j$ is $32(\cos(s,j)-0.55)$ in the centered embedding space. Include an unmatched option with score zero. A softmax gives probabilities $p_{sj}$, with literal reports treated as certain. For each proposed match, add a correction

$$
 \operatorname{clip}\left(\frac{4 \sum_{r\ne s}\sum_k p_{rk}B_{kj}}{\sqrt{\max(1,\sum_{r\ne s}\sum_k p_{rk})}},-4,4\right).
$$

Only statements $r$ in the same note contribute. A clause cannot reinforce its own guesses. We then recompute soft assignments once. This heuristic can learn a writing convention as easily as a clinical association. We chose the numbers governing this update after checking a range on the ovarian development cases. The other cohorts share the same set of inserted statements. All six remain development data.

### What transferred?

The six-cohort average of squared correlations with the conditional state is below. All methods use the same discovered report groups. The encoder names refer to the Qwen3 Embedding family. The first two columns are the comparison to the best prediction from those reports alone. The last column compares with the underlying simulated state on the new phrasing. The average information about that state in the observed reports was about .646.

| New patient matching method | Usual | Changed | Changed, against underlying state |
|---|---:|---:|---:|
| Literal matches | .993 | .000 | .000 |
| 0.6B, statement alone | .958 | .335 | .220 |
| 0.6B, with neighbors | .967 | .448 | .294 |
| 8B, statement alone | .974 | .665 | .437 |
| 8B, with neighbors | .977 | .758 | .496 |

The 8B encoder with neighbors did preserve orientation after the change. Its mean signed correlation with the conditional state was .864. This is a result for a particular set of written statements and surrounding notes. Changing the terminology of the questions, creating a new report format, or removing repeated observations could have different consequences.

## Did better measurement lead to better treatment predictions?

The treatment scenarios include zero and constant effects, a single modifier, products of two or three modifiers, and a combination with shared prognosis. The scoring target is the arm mean conditional on all relevant recorded observations. A patient's actual state can remain uncertain. The model receives context features, assigned treatments and factual responses only. We score the same 512 query patients under the two writing conditions. The results are the percentage reduction in squared error for within-study differences in patient benefit, relative to giving everyone one effect.

| Development data and measured features | Binary | Continuous | RMST |
|---|---:|---:|---:|
| Vignettes only, familiar statements | 69.2 | 90.0 | 66.4 |
| Vignettes only, changed, literal matches | 0 | 0 | 0 |
| Vignettes only, changed, 0.6B | 26.6 | 31.2 | 27.0 |
| Vignettes only, changed, 8B | 50.4 | 61.6 | 49.2 |
| Whole charts, familiar, literal matches | 60.7 | 89.9 | 66.4 |
| Whole charts, changed, literal matches | −.05 | −.01 | −.06 |
| Whole charts, changed, 0.6B with neighbors | 26.8 | 27.1 | 25.0 |
| Whole charts, changed, 8B, statement alone | 35.5 | 43.9 | 36.5 |
| Whole charts, changed, 8B with neighbors | 41.9 | 55.4 | 44.9 |

The first four rows use only the discovered measurements in 144 studies per endpoint over twelve populations with both randomized and observational assignments. The last five use the same type of measurements in 36 studies per endpoint over six different populations with observational assignment. Their absolute numbers are not a paired comparison of the effect of longer notes. Within each panel, comparisons across wording and matching use identical treatments, outcomes and target patients.

In the whole-chart test with changed wording, the larger encoder with neighbors gave average-effect RMSEs of 2.50 percentage points for binary outcomes, .10 noise units for continuous outcomes and 1.75 percentage points of the RMST horizon. Using the default chart features alone gave 3.56, .17 and 3.02. Combining those default features with the discovered measurements yielded 2.54, .11 and 1.84 and personalization gains of 37.2%, 54.3% and 42.7%. In this test the mechanism uses only the inserted observations. Extra text can be a distraction.

These exercises show the value of organizing repeated descriptions and interpreting a change of wording. Finding naturally occurring clinical measurements remains an open question. The [learned reader comparison](pfn_estimator_new_patients_2026-12-19.md) supplies no inventory of recurring questions or written descriptions of the target features.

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
python -m scripts.estimator_lab.report_inputs research_models/study_effects lab/report_whole 3 0 4 1 5 2 --whole --all-statements
python -m scripts.estimator_lab.report_inventory 3 0 4 1 5 2
python -m scripts.estimator_lab.reports_local 3
python -m scripts.estimator_lab.report_replay 3 0 4 1 5 2
python -m scripts.estimator_lab.writing_pairs lab/prose/large.csv {6..17} --models large --styles .5 .88 1 --only --link
python -m scripts.estimator_lab.report_inputs research_models/study_effects lab/report_plain {6..17} --encoders small large
python -m scripts.estimator_lab.narrative_language 3 0 4 1 5 2
python -m scripts.estimator_lab.narrative_neighbors 3 0 4 1 5 2
p=lab/narrative_language
python -m scripts.estimator_lab.narrative_language 3 0 4 1 5 2 --encoder "$QWEN"
python -m scripts.estimator_lab.narrative_language 3 0 4 1 5 2 --encoder "$QWEN8" --mode large
python -m scripts.estimator_lab.background_language "$p/quick.csv" 3
python -m scripts.estimator_lab.language_context "$p/ctx_first.csv" 3 --cutoffs .55 .45 .65
python -m scripts.estimator_lab.language_context "$p/small.csv" 3 0 4 1 5 2 --strength 0 4 --features "$p/values"
python -m scripts.estimator_lab.language_context "$p/large.csv" 3 0 4 1 5 2 --strength 0 4 --mode large --features "$p/values8"
w=research_models/study_effects/regression.npz
python -m scripts.estimator_lab.report_panel research_models/study_effects {6..17} --model "$w" --out lab/report_final
python -m scripts.estimator_lab.report_panel research_models/study_effects {0..5} --whole --root lab/alternatives --model "$w" --out lab/whole_final
python -m scripts.estimator_lab.report_panel research_models/study_effects {0..5} --whole --root lab/alternatives --model "$w" --out lab/whole_context --neighbors small
python -m scripts.estimator_lab.report_panel research_models/study_effects {0..5} --whole --root lab/alternatives --model "$w" --out lab/whole_big --neighbors large
python -m pytest -q tests/test_estimator_phrase_groups.py tests/test_estimator_narratives.py tests/test_estimator_neighbors.py tests/test_estimator_reader.py
~~~

The replay step verifies that the context vocabulary reproduces the full reader output before selecting alternatives. The patient-level matrices, vocabulary and sentence vectors are private to the experiment.
