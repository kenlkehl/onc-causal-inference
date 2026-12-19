# Can an unknown signal survive inside a long oncology history?

The [separate clue experiment](pfn_estimator_unspoken_2026-12-19.md) puts several weak indicators of each hidden trait into a small set of documents. A clinical chart can contain thousands of other statements. This experiment tests whether one reader can still learn an unfamiliar measurement, while retaining other information in the chart, when given the **entire history**.

## Two kinds of evidence in the same chart

Start with six development cohorts from the unsealed synthetic training corpus, each with 4,096 context patients and 512 new patients. These cancer families were withheld from training the [neural reader](pfn_estimator_note_reader_2026-12-18.md). Remove the structured summary from every note. Keep the remaining phrasing, timing, other numbers, irrelevant details, repeated sentences and differences between writers. Many original findings are still written in a fixed form.

Add two pretreatment documents with anonymous words and no key to their meaning. There are 320 possible words. Each of 9 to 12 new characteristics leaves 8 to 10 clues. No word is a definitive statement of any characteristic. Clues may have either direction and typically indicate the correct state with probability .705, .765 or .825. A clue can have either of two spellings. Some populations have unequal spelling frequencies and uneven clue reliability. Irrelevant words also appear. All are shuffled and divided between the two documents. The mapping from words to hidden characteristics changes with each new population.

This is a **controlled insertion of synthetic clues**. The new vocabulary is unusual compared with earlier patients. The inserts are analogous to an unfamiliar set of codes recorded alongside narrative notes. They do not require understanding prose, resolving clinical ambiguity or following an argument across visits. The [wording experiment](pfn_estimator_synonyms_2026-12-18.md) asks a different question about language.

## How the reader finds words to group

Every version has access to the same self-supervised neural features, contrasts between recurring statements and timing of learned document groups. Three additional readers explore patterns of weak indicators. They never receive which documents were added, which terms are informative, the number of traits, values of those traits or their roles. Learning these features takes only the dated notes of the context patients and, for the weighted version, a fixed reference built on separate patients.

* The **frequency** reader uses binary indicators for up to 768 common words in the study. It estimates separate states from patterns of co-occurrence and exclusion.
* The **weighted** reader compares how often a term appears here with how often it appeared in the earlier corpus. There is no clinical name list. A term can be a word, a short word sequence or part of a document opening. It can enter the study's vocabulary even if absent from the earlier corpus.

For the weighted version let $p_j$ be the fraction of current context records containing term $j$, $q_j$ its background frequency with one added presence and absence, and $r_j$ the frequency of repetition across notes among carriers. The local vocabulary ranks terms by
$$
[p_j(1-p_j)]^{0.36} [\log(p_j/q_j)]_+^{0.65}(0.6+r_j)^{0.4}
$$
and keeps up to 1,536. There are also prevalence limits. Define $a_j=[\log(p_j/q_j)]_+^2$ and rescale the vector by its maximum. Multiply the off-diagonal correlation between terms $j$ and $k$ by $a_j a_k$. Use the same weighting when estimating the noise spectrum from shuffled data. The [implementation](../oci/estimator_lab/enrichment.py) then uses the same sparse rotation, grouping of mutually exclusive terms and two-state probability model as in the smaller experiment. It can add at most 32 estimated traits. Computation is local. No external text model is needed.

### Why background frequency matters

A set of phrases that are copied together can dominate the spectrum of a correlation matrix. This can hide weaker relationships even if all the relevant words are available. Consider an ideal block of $m$ equally informative indicator variables with off-diagonal correlation $r>0$ after flipping any opposite signs. With the diagonal removed, the largest eigenvalue is $(m-1)r$. Multiplying each variable by a common weight $a$ changes the eigenvalue to $a^2(m-1)r$. This can let a group with many weak sources of evidence compete with a large group of words describing a routine documentation pattern. Both word selection and weighting matter. The scaling can also suppress genuine features that recur at similar rates in every population.

On the first development cohort the original common-word version yielded almost zero squared correlation with the new traits' optimal record-based estimates. Using the local vocabulary alone with 512 terms produced .987. With 768 terms this fell to .003. More terms can increase the number of strong competing directions without increasing the 32 available slots. The squared log-frequency weighting produced .984 at both 768 and 1,536 terms. I used exponent two and 1,536 terms for the subsequent checks. This choice used a **development measurement diagnostic on the first cohort**. Results on that cohort inform the design. None of these cohorts constitute a sealed clinical test.

### Learning from words in the current study

The background frequency turned out to be a fragile signal. With the same 1,536 candidates, I changed the earlier corpus frequencies as if some of those records also included the anonymous vocabulary, with **a different mapping** to patient traits. Even a 2% share was enough to make many of the indicators too ordinary compared with competing terms. This is a sensitivity test of the weights, holding the current records and candidate pool fixed. Averaged over six cohorts, the diagnostic squared correlation fell from .959 at zero to .018 at 2% and .002 at 10%.

A third [reader](../oci/estimator_lab/inventory.py) learns from the co-occurrence of words within the study. It takes up to 2,048 words with high variance in **patient-level** presence. It filters duplicates, adjusts correlations for sampling noise and discounts words in large, strongly correlated blocks. Each selected feature uses only the current context histories. Hashing and ranking by prevalence can lose rare language. The reader does not interpret word order or negation.

Let $R$ denote the filtered off-diagonal correlations. Estimate a noise level $b$ as the median column sum of squares in a control matrix prepared the same way after independently shuffling each input column. Replace $R$ by $WRW$, with
$
 W_{jj} = \left(\frac{\lambda}{\lambda+[\sum_i R_{ij}^2-b]_+}\right)^{1/2}.
$

For a pure block with effective correlation $r$ and negligible noise, its leading eigenvalue becomes
$
 \frac{\lambda(m-1)r}{\lambda+(m-1)r^2}.
$
At fixed $r>0$, this approaches $\lambda/r$ as the block grows. Copying together hundreds of words can no longer make their influence grow without bound. This also discounts very strong, real clinical patterns. The ordinary neural, phrase and timing features stay in the model.

Apply the same weights to the shuffled noise matrix. Retain up to 32 directions with eigenvalue above 1.1 times its largest eigenvalue. Apply sparse rotation and the [categorical measurement model](pfn_estimator_unspoken_2026-12-19.md). I explored vocabulary size and $\lambda$ on cohort one. With 1,536 or 2,048 terms and $\lambda$ of .10 or .25, all four combinations scored about .998 on the diagnostic below. I used 2,048 and .25 for the subsequent check.

### What the numbers measure

The evaluator can compute $E[H\mid\text{clues}]$ under the true measurement rule, where $H$ is an underlying binary trait coded $-1,+1$. For a diagnostic only, pair learned coordinates to these conditional means by maximum absolute correlation on the context. Measure squared correlation on new patients, counting unmatched traits as zero. Repeat the diagnostic with $H$ itself. The pairing does not enter outcome estimation. A high squared correlation does not establish calibration.

| Development cohort | Context reader vs conditional mean | Context reader vs hidden trait | Mean squared conditional mean |
|---|---:|---:|---:|
| Breast | .998 | .725 | .711 |
| Liver | .999 | .876 | .885 |
| Lung | 1.000 | .959 | .962 |
| Ovary | .972 | .741 | .756 |
| Rectum | .996 | .852 | .852 |
| Testis | 1.000 | .931 | .924 |

The last column estimates how much of the hidden sign is predictable in principle, averaged over traits. The last two columns are estimates of different expectations on 512 patients. A few differences in either direction are expected from sampling. Even learning almost exactly what the clues can tell us often leaves considerable uncertainty about the patient. A model can still fail if the clinician choosing treatment has access to additional information.

### What the treatment studies ask

For the original records we reuse the same observational response scenarios as in the development comparison. For the mixed histories, baseline prognosis and treatment preference involve both cancer findings and dispersed signs. The prescribing probability depends on the information in the records. The actual outcome depends on the underlying patient. Six laws give a null, a constant effect, one dispersed modifier, three dispersed modifiers, two dispersed modifiers combined with a directly documented disease feature, and overlapping interaction terms involving prognostic features. The binary response is generated with a bounded risk difference. The continuous response varies in location and scale. Restricted survival is a mixture of early events and later follow-up with independent censoring within each treatment group.

The [evaluator](../scripts/estimator_lab/mixed_panel.py) computes the mean treatment response conditional on documented clinical findings and the information contained in the additional words. For the new signs the required expectations are products of their conditional means. The simulator's true conditional means appear only in the scorer. The estimator receives observed records and factual responses. In particular, it does not receive a switch indicating a law involving new signs. Every comparison uses the same patients, observations and fitted study model.

## Did the new measurements change the treatment predictions?

In the histories with extra words we have six populations and six laws each. Center each effect on its study average and compare with assigning a single benefit. Positive gain is the percent of that squared error avoided. Other columns are root mean square errors across these same 36 applications, including the null and constant cases. Arms and calibration pool both treatments. Binary units are percentage points, continuous units are noise standard deviations and RMST units are percent of the horizon.

| Outcome | Reader | Gain | Patient effect | Average effect | Arms | Calibration |
|---|---|---:|---:|---:|---:|---:|
| Binary | Primary | 1.94% | 8.89 | 2.42 | 6.12 | 2.07 |
| | Frequency | 1.91% | 8.88 | 2.37 | 6.11 | 2.00 |
| | Weighted | 56.50% | 6.00 | 1.87 | 4.60 | 2.16 |
| | Context | 67.65% | 5.28 | 1.94 | 4.38 | 2.20 |
| Continuous | Primary | 2.47% | .436 | .093 | .283 | .071 |
| | Frequency | 2.48% | .437 | .093 | .283 | .070 |
| | Weighted | 84.62% | .185 | .074 | .140 | .055 |
| | Context | 91.98% | .144 | .076 | .125 | .054 |
| RMST | Primary | 0.28% | 6.89 | 1.85 | 4.85 | 1.81 |
| | Frequency | 0.19% | 6.89 | 1.86 | 4.85 | 1.83 |
| | Weighted | 54.45% | 4.71 | 1.45 | 3.75 | 1.94 |
| | Context | 65.93% | 4.15 | 1.49 | 3.62 | 2.01 |

For the context reader the personalization scores depend on what kinds of evidence must be combined.

| Law | Binary | Continuous | RMST |
|---|---:|---:|---:|
| One dispersed measurement | 98.0% | 99.1% | 97.4% |
| Three dispersed measurements | 64.6% | 97.3% | 69.4% |
| Two dispersed and one documented | 50.8% | 86.7% | 46.0% |
| Overlapping terms | 36.8% | 76.6% | 23.0% |

These large effects occur in a deliberately favorable setting. The words are unusual, occur together repeatedly and obey stable rules. The methods were developed on related synthetic examples. The scores fall when a known and an unfamiliar feature need to interact. The improved arm predictions also came with **worse** grouped calibration for binary outcomes and survival. When the context reader was added to ordinary histories without implanted words, the geometric mean ratio for patient, average and both arm errors versus the primary reader was 1.001 for binary, 1.006 for continuous and 1.000 for RMST. We found little advantage on those histories.

There are only six independent populations. The shared experimental layout contributes more to agreement across cohorts than is likely across real clinical sites. A clinical study should always test whether the measurement persists when the writer, vocabulary, documentation intensity or observation pattern changes.

## Reproduction

Use the local configuration for [learning from notes](pfn_estimator_note_reader_2026-12-18.md), the same unsealed development corpus and a fitted bundle. All patient files stay local. Existing caches are not overwritten. Use separate fresh output directories.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.estimator_lab.mixed_inputs lab/release 0 1 2 3 4 5
python -m scripts.estimator_lab.localized 0 1 2 3 4 5
python -m scripts.estimator_lab.weighted_inputs 0 1 2 3 4 5
python -m scripts.estimator_lab.inventory_inputs 0 1 2 3 4 5
python -m scripts.estimator_lab.weighted_inputs 0 1 2 3 4 5 --source lab/inventory --out lab/within --context-only
python -m scripts.estimator_lab.background_shift lab/word_pressure.csv 0 1 2 3 4 5
python -m pytest -q tests/test_estimator_inventory.py tests/test_estimator_reader.py tests/test_estimator_enrichment.py
~~~

For the treatment comparison use the [panel scorer](../scripts/estimator_lab/banks.py) with `clean`, `mixed`, `augmented`, `weighted` and `within` and six blocks each. The [summary program](../scripts/estimator_lab/mixed_report.py) checks the patient alignment, requires complete pairs and checks the reader fingerprint independently of the treatment model. The mixed records were encoded before the treatment combination weights finished fitting.

The Python option `model.with_word_factors()` and CLI option `--word-factors` use the context reader. For comparison, `method="frequency"` and `method="enriched"` switch to the original common-word and background-weighted methods. Without this option the model uses neural, phrase and timing features. The independent [predeclared experiment](pfn_estimator_confirmation_2026-12-18.md) keeps its original input comparisons.
