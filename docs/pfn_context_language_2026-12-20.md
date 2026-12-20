# Which findings were already in the text, and which survived compression?

December 20, 2026 · Six synthetic development cohorts · Exploratory representation study

**A reader can lose a measurement that is easy to find in the text.** In these charts a single statistically selected expression predicted several binary findings almost perfectly. The [reader trained without historical treatment outcomes](pfn_learning_without_trials_2026-12-20.md) missed many of them. The distinction matters because a missing fact calls for better data collection. A fact lost in compression might be recovered by changing the learning method.

We studied 4,096 context patients and 512 additional patients per cancer. We removed the repeated standardized summary in the chart. The remaining notes still use required wording for some conditions. These are unusually favorable circumstances for a reader based on occurrence patterns. This study measures performance under those conditions. It cannot establish what nurses, oncologists or other writers would document in another setting.

## Diagnostic with privileged labels

The [evaluation script](../scripts/estimator_lab/context_word_check.py) looks for expressions associated with each clinical measurement. It receives the documented values for context patients to do this. It sees the vocabulary in each study and has access to two versions of each expression, presence and the logarithm of one plus the count. The [vocabulary](../oci/note_learning/segments.py) is learned by successively merging subword pairs from the context notes, without allowing sequences to cross a note boundary.

Center each candidate and the measured quantity among patients with an observed measurement. Choose the expression with the highest absolute correlation. Subtract the fitted linear contribution. Repeat the selection on the residuals. A term can be chosen again. Retain only the R² on the additional patients after one, four or sixteen steps. No word indices, predictions or estimated coefficients are passed to a reader. The treatment model has no access to the clinical labels in this evaluation.

| Measurements | Field and cohort combinations | 1 step | 4 steps | 16 steps |
|---|---:|---:|---:|---:|
| Two observed values among the 70 shared fields | 114 | .980 | .997 | .995 |
| More values among the shared fields | 299 | .349 | .513 | .594 |
| Cancer-specific fields | 48 | .814 | .896 | .920 |

Entries are median held-patient R². We required at least 100 observations and measurable variation in both context and prediction samples. The first row includes, for example, an ordinal field observed in only two categories in one cancer. Across cancers a single expression yielded mean R² of .922 for receiving help with daily activities, .934 for incontinence, .992 for a cognitive flag, and 1.000 to the displayed precision for a prior myocardial infarction. A count of several frailty indicators yielded .311 after one step and .858 after sixteen. These figures describe what could be recovered **if we could supply examples of the individual measurements**.

## Learning without any measurement labels

The [co-occurrence reader](../oci/representation_lab/lexical_covariance.py) tries to find terms that provide repeatable information about one another. Its inputs are just a count matrix and a context boundary. It does not see the names of any terms, the number of clinical factors, treatment, outcomes or target measurements. It fits all scores and choices inside the current context.

Take indicators $B_j$ for whether an expression occurred in any of the notes. Require at least 24 people with and 24 without the expression. Center and scale the indicators with a standard-deviation floor of .10. Project away the first six principal components, which can capture broad patterns in documentation. This can also remove real signal. Keep an identical version without this projection for comparison.

Split the context patients at random into two groups of sizes $n_1,n_2$. In each group, compute the correlation $r_{jk}$ of every pair of residualized occurrence indicators. Define a signed weight

$$
w_{jk}=\operatorname{sign}(r^{(1)}_{jk}+r^{(2)}_{jk})\left[r^{(1)}_{jk}r^{(2)}_{jk}-
\frac{2\log p}{\min(n_1,n_2)}\right]_+,\qquad w_{jj}=0 .
$$

Here $p$ is the number of expressions retained. Under an idealized independent sample split with a fixed projection, two noisy estimates of a correlation have a product whose expectation is the product of their expectations. Squaring one estimate adds its variance. This motivates the cross-product. The two groups share the vocabulary and the initial projection. The cutoff is for regularization and has no significance-level interpretation.

Sum the absolute weights to get $h_j$. Use [pivoted QR](../oci/note_learning/volume.py) on the residualized columns after rescaling them by $\sqrt{h_j/(.5+h_j)}$. This favors columns with repeatable associations while giving less credit to another version of information already selected. The final 80 coordinates use these selected columns as anchors. Compare the anchors alone with a version averaging in the signed neighboring features. The added terms receive at most half of the total absolute coefficient mass. A new patient is transformed by the same linear combination of presence indicators.

## What the learned features preserved

| Representation | Shared binary, mean R² | Median R² | Number above .8 of 114 | Cancer-specific, mean R² |
|---|---:|---:|---:|---:|
| Phrases distinctive to this study | .371 | .316 | 9 | .437 |
| Phrases with visit counts and trajectories | .412 | .421 | 22 | .414 |
| Raw anchors, without projection | .543 | .704 | 52 | .016 |
| Grouped expressions, without projection | .582 | .875 | 61 | .021 |
| Anchors after projection | .640 | .803 | 57 | .064 |
| Grouped expressions after projection | .677 | .885 | 68 | .068 |
| Reference with historical outcome supervision | .904 | .986 | 105 | .690 |

A separate linear diagnostic predicts each quantity from the learned representation. The first two rows had 64 and 244 columns. The four anchor comparisons have 80 and the reference has 144. Grouping improved the mean R² for help with daily activities to .745, incontinence to .935, the cognitive flag to .879 and prior myocardial infarction to .804. Recovery of some variables was uneven. For example, five populations had an R² above .94 for prior myocardial infarction with grouping and the sixth was around zero. The weak recovery of cancer-specific findings argues for using the new measurements alongside the [distinctive phrases](pfn_unlabeled_words_2026-12-19.md).

### Can the count of one expression reveal its value?

Some characteristics might be recorded once and have few other clues. Suppose an expression has count $C=B+P$ in one person's notes, where $B$ is a Bernoulli variable with probability $p$ and $P$ is independent Poisson noise of mean $\lambda$. Then for $\mu=E[C]$ and $f=\Pr(C=0)$,

$$
-\log f-\mu=-\log(1-p)-p.
$$

The right side increases strictly from zero for $0<p<1$. In contrast, for any mixture of Poisson counts alone, Jensen's inequality gives $f\ge \exp(-\mu)$ and the left side is nonpositive. Seeing fewer zeros than expected can flag a one-time observation even without another correlated term. A form field or a piece of formatting could also trigger it.

The [occupancy model](../oci/representation_lab/occupancy.py) estimates $p$ from the positive part of the empirical gap, bounding $p$ by $\mu$. A second estimate first subtracts twice the approximate standard error of the gap. The first-order influence of one person is $-(1_{\{C=0\}}-f)/f-(C-\mu)$, with variance $(1-f)/f+\operatorname{Var}C-2\mu$. For $c>0$, the conditional probability of the one-time occurrence is $pc/[pc+(1-p)(\mu-p)]$. A count of zero gives probability zero. We select 80 such probabilities using residual column variation. We also test selecting 64 after projecting out the existing 80 grouped expressions during selection. Their values in a patient are computed directly from term counts.

The score retained 506–633 potentially usable expressions per cohort, before choosing a low-dimensional representation. On the shared binary fields its 80 coordinates alone yielded only .049 mean R² with discounting and .050 without. They did better on the cancer-specific findings, averaging .240. There the complement to the original three sources was more useful. Mean R² increased from .414 to .553. Adding 64 terms selected after accounting for the 80 grouped expressions gave .558 when all sources were combined. This 388-column combination reached .766 mean and .933 median R² on the 114 shared binary field–cohort pairs. It has substantially more columns than the 144-coordinate supervised reference. A more informative representation can be harder to use with a limited number of treatment observations.

## Reproduction

Use the [local language counts](../oci/note_learning/measurement.py) from the same six cleaned development sets, plus the [phrases](pfn_unlabeled_words_2026-12-19.md), [visit counts and trajectories](pfn_learning_without_trials_2026-12-20.md). Only the diagnostic step and the scoring routines may use the measured targets. The [phrase tests](../tests/test_lexical_covariance.py) verify recovery of unknown, redundant events in noise. The [occupancy checks](../tests/test_occupancy.py) include the inverse probability calculation and effects of applying a new patient in isolation.

~~~bash
w=lab/reader_work
d="$w/language"
python -m scripts.estimator_lab.context_word_check "$d/diagnostics.csv"
python -m scripts.estimator_lab.lexical_covariance "$d/graph" {0..5}
python -m scripts.estimator_lab.occupancy "$d/occupancy" {0..5}
graph=(python -m scripts.estimator_lab.reader_panel "$d/analysis" {0..5}
       --probes --views view_{graph,unadjusted}_{grouped,pivot})
"${graph[@]}" --paths "$d/graph/develop"
"${graph[@]}" --report "$d/probes"
reads=(--paths "$d"/{graph,occupancy}/develop
       "$w"/{foreground/develop,tree/values/develop,anonymous/values/develop})
count=(python -m scripts.estimator_lab.reader_panel "$d/occupancy/dev" {0..5}
       --probes --views view_{plain,frequent,graph_grouped+view_uncovered}
       view_{graph_grouped+view_uncovered,frequent}+view_unlabeled_phrase+view_clock+view_cut)
"${count[@]}" "${reads[@]}"
"${count[@]}" --report "$d/occupancy/probes"
trial=(python -m scripts.estimator_lab.reader_panel "$d/clinical" {0..5}
       --views view_unlabeled_phrase+view_clock+view_cut+view_{graph_grouped,graph_pivot,unadjusted_grouped})
"${trial[@]}" "${reads[@]}"
"${trial[@]}" --report "$d/summary"
extras=(python -m scripts.estimator_lab.reader_panel "$d/occupancy/clinical" {0..5}
        --views view_unlabeled_phrase+view_clock+view_cut+view_{graph_grouped+view_uncovered,frequent})
"${extras[@]}" "${reads[@]}"
"${extras[@]}" --report "$d/occupancy/summary"
~~~

## Which features helped treatment estimation?

The extra information about common binary fields did little to improve the treatment contrast. What helped most was preserving evidence about cancer-specific findings. For the single cancer-specific modifier, adding the 80 occupancy features increased the fraction of treatment variation recovered from 18% to 34% for binary, 22% to 37% for continuous and 20% to 32% for RMST outcomes. The same addition had little effect on the timing pair or the three-way interaction. The clinical relevance of this result depends on how often a finding appears once in a new documentation system.

The reference has distinctive phrases, visit features and trajectories inferred from the words around numbers. All additions use only pretreatment text. The last input for each endpoint adds the grouped expressions and the 64 complementary count features. Results combine all 30 conditions per endpoint. Errors use percentage points for binary, units of the simulation noise for continuous and percentage of the horizon for RMST. Arm error pools the two mean outcomes. Calibration uses groups ordered by the corresponding arm prediction.

| Outcome | Added features | CATE | ATE | Arm error | Calibration 0 | Calibration 1 | Variation recovered |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | None | 7.70 | 2.37 | 13.34 | 2.76 | 2.53 | 12.8% |
| Binary | Grouped expressions | 7.76 | 2.36 | 13.17 | 2.68 | 2.42 | 11.5% |
| Binary | Occupancy | 7.55 | 2.35 | 13.25 | 2.72 | 2.45 | 16.5% |
| Binary | Both | 7.55 | 2.37 | 13.04 | 2.71 | 2.43 | 16.6% |
| Continuous | None | .270 | .080 | .612 | .104 | .099 | 23.3% |
| Continuous | Grouped expressions | .270 | .081 | .592 | .099 | .097 | 23.1% |
| Continuous | Occupancy | .265 | .082 | .604 | .105 | .098 | 26.7% |
| Continuous | Both | .266 | .082 | .584 | .100 | .096 | 26.0% |
| RMST | None | 8.86 | 2.22 | 11.89 | 2.75 | 2.92 | 27.1% |
| RMST | Grouped expressions | 8.85 | 2.22 | 11.65 | 2.74 | 2.88 | 27.2% |
| RMST | Occupancy | 8.67 | 2.20 | 11.79 | 2.77 | 2.84 | 30.2% |
| RMST | Both | 8.68 | 2.19 | 11.57 | 2.72 | 2.81 | 30.0% |

The larger input improved arm prediction on all three endpoints. The two count options were close for CATE and neither solved the interaction problem. The shared wording and the repeated use of these development cohorts make these exploratory findings. They support testing text representations with a broad mix of prediction questions.
