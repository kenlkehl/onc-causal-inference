# How much supervision does a new feature map require?

Suppose a hospital or research group has a trained neural encoder and provides new, dense patient embeddings. An interaction may depend on three underlying patient characteristics, each spread over many columns. Can we find useful combinations of those columns when past patients have only one observed response each?

This is a follow-up to the [experiment with 3,072 randomized responses per historical patient](pfn_estimator_encoding_2026-12-19.md). It changes the information used to learn **the map after the encoder**. The encoder itself has already used many synthetic studies during training. Even the label-free map in this comparison works on top of that supervised encoder. The separate [paired-history experiment](pfn_estimator_paired_records_2026-12-19.md) removes treatment supervision from the reader altogether.

## Design

Use the same 23,488 auxiliary people from 15 cancers and the same 23,552 people in the target studies. Fit maps separately for each of three 500-dimensional representations.

* The expanded representation spreads 64 learned features over 500 columns with no loss of information.
* The cluttered representation adds 436 independent noise directions before rotation.
* The nonlinear representation uses a saturating function and adds noise.

The learner does not receive the transformation. New patients need only their dense embeddings. Historical and target populations must share the same representation for a map to transfer. None of the methods gets treatment responses for the new patients it predicts for, synthetic means, the clinical covariate table or the generating equation. The study estimator sees the context patients' embeddings, factual treatments and outcomes.

### One, eight or 64 observed treatment responses per historical patient

Keep the first 64 historical trials, without choosing them according to their performance. Randomly allocate study memberships in blocks within each cohort on a training and a separate reference split. Reveal one, eight or all 64 studies per person. The smaller sets are contained in the larger ones. The [fitter](../oci/learned_axes/limited.py) sees missing values in both the treatment and response arrays for all other cells, including on the reference split. Within any trial a patient only has one observed treatment and one observed response. The original 3,072-trial result is an additional reference. Moving from 64 to 3,072 increases both depth and breadth of supervision.

The reference split estimates a mean for each trial. For every trial, form the two correlations between the learned embeddings and the centered response with and without multiplication by the treatment sign. Subtract means separately within each historical cohort before computing associations. Learn up to 64 directions with the [same sparsity penalty](pfn_estimator_encoding_2026-12-19.md). All historical embeddings help estimate the covariance, including those from people who did not contribute to a particular trial. One response per person leaves about 350 observations per trial to estimate an association with 500 columns. Supplying more prior studies with the same total number of response observations would make that problem harder.

### Using only the words observed alongside historical embeddings

The alternative map is fitted before opening the randomized response files. Each historical person has one embedding plus the source text used to make it. Use every unit of the existing learned tokenizer. For each patient let a column $v$ record the square root of the fraction of that patient's tokens belonging to one vocabulary entry. No vocabulary item is specified by hand. The algorithm treats the anonymous columns as possible measurements. This works for other aligned views of the patient too.

We want measurements associated with the embedding within cohorts. A large empirical association might happen by chance, especially if the embedding width is high. Let $Z$ be the matrix of historical embeddings after within-cohort centering and whitening. Let $v_g$ be the values of one measurement after centering within cohort $g$, whose size is $n_g$. With $N=\sum_g n_g$, the vector of observed associations is

$$
 m_v=\frac{\sum_g Z_g^\top v_g}{\sqrt{N\sum_g\|v_g\|^2}}.
$$

Suppose that within each cohort we independently randomly permute the entries of $v_g$. Conditional on the data, each permuted vector has mean zero. Its covariance is $\|v_g\|^2(I-\mathbf{1}\mathbf{1}^\top/n_g)/(n_g-1)$. Thus

$$
 E_{\rm perm}\|m_v\|^2 =
 \frac{\sum_g \|Z_g\|_F^2\|v_g\|^2/(n_g-1)}
 {N\sum_g\|v_g\|^2}.
$$

Subtract that quantity from the observed squared length and retain at most 3,072 anchors with the largest positive differences. Fit the same sparse factorization to their $m_v$. This selection uses no treatment outcomes. The calculation removes the average permutation contribution. Searching across thousands of correlated tokens still allows chance associations among the chosen features. An anchor may also encode a writer's habits or documentation frequency. Transfer to different patients is the relevant test.

Both the score above and the matrix of inner products among anchors remain invariant to orthogonal changes of the whitened input coordinates. The [orientation argument](pfn_estimator_encoding_2026-12-19.md) therefore still applies when whitening keeps the same patient subspace, the same anchors are selected in the same order and numerical rank and optimization are stable. Invariance says nothing about the accuracy of the directions learned from weak or irrelevant anchors.

## Reproduction

Start with the [frozen encodings, historical responses and reference results](pfn_estimator_encoding_2026-12-19.md) and the original auxiliary note tokens.

~~~bash
for view in expanded clutter nonlinear; do
    python -m scripts.estimator_lab.orientation_budget lab/limited "$view"
done
python -m scripts.estimator_lab.budget_test lab/limited/predictions {0..11}
python -m scripts.estimator_lab.budget_test lab/limited/predictions {0..11} --report lab/limited/summary
~~~

The `pieces` map uses the original vocabulary. The number in the other labels is the number of revealed prior trial responses for each historical person. The reference comparison verifies the study fingerprint including the observations and evaluation targets. Metrics use the [same definitions](../scripts/estimator_lab/metrics.py) across comparisons.

## Results with the same patient embeddings

The choice of training information made a large difference. Predicting word frequency patterns in the historical charts gave the model useful directions even when we supplied no responses to this step. The neural encoder underneath had already learned from historical outcomes. These results do not tell us how well an entirely unsupervised system would work.

This table uses the 500-dimensional representation with 436 independent noise directions. It reports the reduction in squared error of differences between patients compared with assigning a common effect. Each entry pools 120 scenarios on the same people with 20,480 context patients. The simulated patients and all clinical predictors were held fixed across the five maps.

| Information used for the map | Binary | Continuous | RMST |
|---|---:|---:|---:|
| One historical trial per person | 0.0% | 1.5% | 1.1% |
| Eight | 5.4% | 6.5% | 6.5% |
| 64 | 13.3% | 13.6% | 15.1% |
| Word frequencies alone | 25.2% | 27.3% | 28.5% |
| 3,072 | 29.8% | 32.3% | 33.8% |

Increasing the number of new patients by itself did little when the map had learned from only one prior trial per person. In the binary studies, going from 4,096 to 20,480 context patients raised the gain from −1.0% to 0.0% with that map. With a map learned from words the gain rose from 16.5% to 25.2%. With the full supervision it rose from 19.3% to 29.8%. Varying the style of the embedding also mattered. With no added noise in the 500-dimensional embedding, the one-trial map reached 7.8% at 20,480 patients.

The word-based map also improved error in the overall effect and both arm means over the one-trial map. It rarely matched full supervision. The next table uses the same noisy 500-dimensional embeddings at 20,480. Errors are root mean squares in binary risk points, units of continuous noise or percentage points of the survival horizon.

| Outcome | Map | CATE | ATE | Arm outcomes | Calibration in arms 0 / 1 |
|---|---|---:|---:|---:|---:|
| Binary | One trial | 6.15 | 2.15 | 5.41 | 1.36 / 1.61 |
| | Words | 5.25 | 1.65 | 4.45 | 1.19 / 1.25 |
| | 3,072 trials | 5.04 | 1.44 | 4.15 | 1.07 / 1.11 |
| Continuous | One trial | .275 | .088 | .238 | .044 / .056 |
| | Words | .234 | .067 | .194 | .043 / .048 |
| | 3,072 trials | .223 | .053 | .179 | .036 / .040 |
| RMST | One trial | 6.10 | 2.09 | 5.31 | 1.10 / 1.41 |
| | Words | 5.12 | 1.57 | 4.32 | 1.00 / 1.15 |
| | 3,072 trials | 4.87 | 1.31 | 3.99 | .86 / .98 |

Three-way effects remained difficult. With words, gains in these cases were 2.5%, 6.4% and 2.2%, respectively. With the full trial bank the corresponding gains were 8.3%, 14.2% and 8.7%. These are simulations in overlapping populations. The word map assumes paired historical text and embeddings of the same patients from the same encoder. It cannot reliably invert an arbitrary new representation for which neither is available.
