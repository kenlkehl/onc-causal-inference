# Learning patient features without historical treatment outcomes

December 20, 2026 · Exploratory study on the six synthetic development populations

The [large reader](pfn_estimator_parallel_2026-12-19.md) uses many simulated randomized trials per historical patient. New treatment studies cannot usually provide such supervision for learning a representation. Can information in the historical and current clinical text itself teach a reader enough to be useful?

The three sources considered here are recurring phrases, timing of documentation and repeated measurements. They have different failure modes. A common finding in a new cancer might appear only once in an individual's records. The number of recent contacts can influence treatment and prognosis, even with no unusual wording in any one contact. A number can be uninterpretable without its accompanying words and past values.

These comparisons use **no earlier treatment labels or clinical variable definitions in learning the representation**. The hybrid that uses it has learned how to combine predictors from other simulated studies. It receives each context patient's treatment and observed outcome. The language backbone, tokenizer and historical background word frequencies are also pretrained. We exclude historical *treatment supervision of the features*. This is still a substantial amount of pretraining.

## Combining the sources

* **Words.** Reuse the [64 local directions](pfn_unlabeled_words_2026-12-19.md) learned by comparing how often text fragments occur locally and historically and rotating a low-dimensional space to favor phrase-specific coordinates.
* **Visits.** Fit [12 unsupervised note categories](../oci/estimator_lab/visit_topics.py) using normalized vectors of hashed words in the context patients. Use log counts, two forms of recency-weighted counts and recency of the latest note in each category and overall. These 52 measurements use neither the stored note category nor rules naming types of encounters. The archive also has unrelated predictions. The extraction [reads only the time features and patient order](../scripts/estimator_lab/lexical_choice.py).
* **Numbers.** Use [128 features from the 32 selected trajectories](pfn_unseen_trajectories_2026-12-19.md#can-the-same-32-trajectories-preserve-more-information). The measurement identities are learned by predicting the distributions of the numbers hidden at different places in a text and pooling terms with similar contexts and values. Within each study the selection process rewards the ability to predict a patient's values on other dates. No separate measurement record supplies supervision.

The primary candidate concatenates the three sources. Compare it with words alone, words and visits, and words and numbers. The number of columns grows with each addition. Inspect the error of the two predictions, their calibration, the error of the treatment difference and its average, and the size of spurious effects on zero-effect studies. Compare with the historical-trial reader on the same patients and treatments. This is an exploratory comparison. Seeing recovery of several quantities, particularly improvement in predicting care frequency from visit patterns on the breast population, motivated these combinations.

## Does choosing between words add information beyond counting them?

A patient with a longer history can have more occurrences of every common word. The clinical meaning of a phrase can also depend on its neighbors. The [conditional word model](../oci/representation_lab/lexical_choice.py) asks what appeared **between** two given subwords. For example, a pair of neighboring words could surround either an affirmative or a negative answer. Note boundaries supply a separate symbol and a gap cannot span two notes. The code uses no list of possible words.

For an anonymous context $c$, suppose a randomly selected patient has probability $p_{ck}$ of subword $k$ filling the gap. For an individual $i$ let the probability be proportional to $p_{ck}\exp(\theta_{ick})$. Let $Y_{ick}$ count those choices and $n_{ic}$ count all opportunities. At zero, the derivative of that patient's conditional log likelihood with respect to $\theta_{ick}$ is

$$
S_{ick}=Y_{ick}-n_{ic}p_{ck}.
$$

If the answers are independent given the number of opportunities, the covariance of $S$ within the context is $n_{ic}(\operatorname{diag}(p_c)-p_cp_c^T)$. Scaling by $\sqrt{n_{ic}p_{ck}}$ makes the nonzero eigenvalues of the full model's standardized covariance equal to one. Variation in the distribution of answers across people can then produce directions with larger variance. Nearby gaps overlap. Real notes also repeat text, and a person's diagnosis may affect whether the question arises at all. The covariance calculation motivates the scaling. It provides no statistical test.

Sample up to 1,048,576 subword positions in the 4,096 context histories. Select up to 2,048 pairs by their sample count times the probability that two draws of the middle word differ. Keep the four most common alternatives per pair. Estimate their frequencies on all context patients, with any unlisted fills contributing to the opportunity count. Stabilize the score scaling by using a probability floor of .01. Code a missing opportunity as zero residual. Divide by the square root of the fraction of people with an opportunity, floored at .05, and clip at six in either direction. Learn 64 components using principal directions and the same sparse loading rotation as for phrases.

Append these 64 components to the primary candidate. As a control use the same gaps and alternatives and learn 64 components using log counts and the same coverage scaling and clipping. [Tests](../tests/test_lexical_choice.py) cover the residual formula, note boundaries, missing text, query isolation and exclusion of historical trial features.

## Running the comparison

Use the same six cleaned histories as in the supervised study and [previously prepared](../scripts/estimator_lab/clean_inputs.py) visit features. Supply the [grouped trajectories](pfn_unseen_trajectories_2026-12-19.md) and [foreground language features](pfn_unlabeled_words_2026-12-19.md) from the earlier experiments. The default execution uses a local GPU for the language model's low-rank factorization.

~~~bash
w=lab/reader_work
d="$w/anonymous"
python -m scripts.estimator_lab.lexical_choice "$d" {0..5}
views=(view_unlabeled_phrase view_unlabeled_phrase+view_{clock,cut}
       view_unlabeled_phrase+view_clock+view_cut
       view_unlabeled_phrase+view_clock+view_cut+view_{choice,counts})
study=(python -m scripts.estimator_lab.reader_panel "$d/dev" {0..5} --views "${views[@]}")
paths=(--paths "$d/values/develop" "$w"/{foreground/develop,tree/values/develop})
"${study[@]}" "${paths[@]}" --probes
"${study[@]}" --probes --report "$d/probes"
"${study[@]}" "${paths[@]}"
"${study[@]}" --report "$d/summary"
~~~

## Results

**Automatically discovered numbers and visit times helped.** The three sources together improved the root mean squared error of patient benefit in 17 of 18 comparisons with phrases alone, counting each cancer and outcome type once. They improved average effect error in 16 and combined arm error in all 18. The gap-filling objective offered little further improvement.

Each cell shows CATE / ATE / combined arm error, using percentage points of binary risk, multiples of continuous noise and percentage points of the survival horizon.

| Reading | Binary | Continuous | RMST |
|---|---|---|---|
| Phrases | 8.21 / 2.99 / 17.30 | .306 / .112 / .825 | 10.35 / 3.57 / 15.46 |
| Phrases and visits | 8.11 / 2.65 / 17.05 | .301 / .102 / .817 | 10.05 / 2.73 / 15.31 |
| Phrases and numbers | 7.71 / 2.47 / 13.38 | .275 / .087 / .613 | 9.29 / 2.20 / 12.05 |
| All three | 7.70 / 2.37 / 13.34 | .270 / .080 / .612 | 8.86 / 2.22 / 11.89 |
| All three and gap choices | 7.72 / 2.37 / 13.30 | .270 / .082 / .604 | 8.85 / 2.24 / 11.83 |
| All three and gap counts | 7.72 / 2.37 / 13.27 | .270 / .082 / .602 | 8.85 / 2.24 / 11.77 |
| Reference with historical outcome supervision | 7.00 / 2.00 / 10.22 | .228 / .063 / .464 | 7.56 / 1.64 / 9.09 |

The three-source method recovered 12.8%, 23.3% and 27.1% of the variation in benefit. Under exact null effects the standard deviations of predicted differences were .32 points, .004 units and .24 points respectively. Grouped calibration errors in arms zero and one were 2.76 / 2.53, .104 / .099 and 2.75 / 2.92. For binary outcomes, the lab interaction yielded 25.5% recovery, the timing interaction 0.7% and the triple −0.9%. Correctly recovering large numbers of lab values is only part of the problem.

### Information preserved by the two representations

To see what is missing, use separate diagnostic regressions with the documented measurements from context patients. Compare predictions with documented measurements on new patients, and average the resulting R² values across cohorts. These regressions have privileged supervision. Their predictions do not enter the treatment study.

| Clinical quantity | Three sources | Reference trained with historical trials |
|---|---:|---:|
| Hemoglobin | .929 | .907 |
| Creatinine | .886 | .810 |
| Weight change | .564 | .668 |
| Number of frailty indicators | .562 | .960 |
| Cognitive impairment indicator | .239 | .988 |
| Help with activities of daily living | .077 | .983 |
| Incontinence indicator | −.004 | .985 |

These items illustrate the range of findings after examining the 70 common fields. The discrepancy includes some relatively simple binary findings. The outcome-supervised model has evidence from other simulated patients about which features deserve part of its representation. A method learning from text alone can devote much of its capacity to language or documentation style that predicts other text well. The table motivates checking how much information remains in the complete vocabulary before compressing the notes.
