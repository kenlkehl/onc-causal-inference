# Can the study find a signal that survives in a text embedding?

December 19, 2026 · Representation experiments

One measurement may be spread across several numbers in the vector representing a patient. A diagnostic regression trained to recover that measurement can use all of them. A treatment study never gets the same instruction. It has to learn **which** measurements matter and how they act together from treatment assignments and noisy individual outcomes.

## A control that preserves every bit of information in principle

Take the same 80 text features produced by the shared neural reader. Keep the final 64 features learned from local language unchanged. Compare the original representation with [three independently rotated copies](../scripts/estimator_lab/scramble_axes.py) of the 80, using the same rotations for every site, applied to study and query patients alike. Every pairwise Euclidean distance and inner product is unchanged, up to rounding. There is an exact linear inverse. The [tests](../tests/test_scramble_axes.py) check that property. Fit the same estimator in each new study on all 144 columns. This study treats the columns as potentially meaningful measurements. It does not label them as an arbitrary dense block for blind separation.

For a simple example suppose the original $X_j$ are independent standard normal variables. Write $Z=XQ$ for an orthogonal matrix $Q$. For distinct $j,k$ and distinct $a,b$,

$$
\mathrm{Corr}(X_j X_k,Z_a Z_b)=Q_{ja}Q_{kb}+Q_{jb}Q_{ka}.
$$

Expand the products and use independence. Only the two matching permutations survive. The three-factor result for distinct indices on both sides is a sum of six products. In a diffuse rotation a typical coefficient in $Q$ is of order $1/\sqrt{p}$. A fixed product then contributes very little, even though the original interaction can be recovered exactly by taking the right linear combinations first.

This observation suggests two different ways of improving a system. Historical evidence may help organize the features into useful directions. Alternatively a study estimator might learn to search more general functions of the data. For a finite study the more general search also has a greater risk of fitting noise. Actual clinical features have different distributions, correlations and missingness. The rotation intervention tests sensitivity empirically, without assuming normality of text embeddings.

### What changed in the treatment study?

In each of the three rotations, every population showed higher individual-effect error and higher arm error for each endpoint. The table gives the range of the three aggregate scores. For the original representation, simply moving the first 80 columns to the end reproduced the aggregate RMSE to three decimal places, with small differences in individual studies.

| Outcome | Coordinates | Effect RMSE | Average effect RMSE | Arm RMSE | Personalization gain |
|---|---|---:|---:|---:|---:|
| Binary | Learned | 7.00 | 2.00 | 10.22 | 27.0% |
| | Rotated | 7.80–7.87 | 2.37–2.46 | 12.66–13.14 | 9.4–10.5% |
| Continuous | Learned | .228 | .063 | .464 | 44.6% |
| | Rotated | .290–.293 | .084–.093 | .540–.562 | 10.3–11.3% |
| RMST | Learned | 7.56 | 1.64 | 9.09 | 46.0% |
| | Rotated | 9.60–9.65 | 2.16–2.34 | 11.05–11.35 | 12.5–13.9% |

Calibration by arm also worsened. In the binary experiments, the two errors moved from 2.30 and 2.15 percentage points to ranges of 2.90–3.03 and 2.63–2.85. Continuous errors use the outcome noise scale. RMST errors use percentage points of the horizon. Gain measures the reduction in within-study effect MSE relative to the true average effect.

The evaluator could still recover the lab-by-performance interaction if told the targets and allowed to use the whole embedding. Its R² changed from .849 to .848. Using only the strongest individual coordinate for each component reduced this from .674 to .093–.112. A similar diagnostic using one coordinate per component of the timing interaction went from .542 to between −.015 and .021.

These results establish a dependence of this treatment algorithm on how interactions are represented. They leave open whether it can recover the directions if it explicitly treats a block of inputs as a dense embedding. A [separate test](../scripts/estimator_lab/blind_rotation.py) uses the first rotation with that option enabled. It places the local vocabulary first and labels only the final 80 as a dense block. The existing procedure whitens these columns, attempts independent component analysis and retains a dense representation for additional models. This changes the estimator too. The orientation learned from trial responses stays hidden.

### What happens when the estimator knows the input is a dense embedding?

The estimator saw the 80-dimensional dense block alongside the same 64 local measurements. The particular coordinates it had before the rotation were hidden. Marking the block lets it attempt source recovery. Here are the results for the first rotation. Each triple contains the RMSE for **CATE / ATE / arm outcomes**.

| Outcome | Original | Rotated | Rotated and marked as dense |
|---|---:|---:|---:|
| Binary | 7.00 / 2.00 / 10.22 | 7.84 / 2.41 / 13.14 | 7.94 / 2.69 / 11.28 |
| Continuous | .228 / .063 / .464 | .293 / .093 / .562 | .289 / .110 / .485 |
| RMST | 7.56 / 1.64 / 9.09 | 9.60 / 2.34 / 11.35 | 9.55 / 2.61 / 10.29 |

Telling the estimator which block to process recovered some of the arm accuracy. Average effect error rose on all endpoints. All six populations still had higher error for each of the three measures on all outcomes than the corresponding original representation.

The algorithm finds directions with departures from a normal distribution. Such directions need not correspond to a useful clinical quantity. In two populations all three rotations yielded virtually identical fitted sources after matching their signs and order to those fitted on the original data. Another population showed mean absolute agreement of .89 to .90 and one matched correlation as low as .23. All 80 dimensions were retained in every run. Blind source separation can be numerically sensitive, even with the same initialization in patient space.

## Can language organize the features?

Hold the output width at 80 shared and 64 local features. Use the enrolled patients from the same six development populations throughout. Separate three choices.

* **How the shared encoder is trained.** One encoder learns from simulated randomized trials. One learns to predict [separate pretreatment records](pfn_cross_record_learning_2026-12-19.md) with no treatment or outcome supervision. One starts at the trial-trained checkpoint and fine-tunes using both objectives.
* **How its measurements are oriented.** Fit a sparse basis using either associations with a separate 1,536-trial panel or associations with anonymous token frequencies. The latter uses the square root of the token fraction and up to 3,072 terms ranked by excess association above within-cohort permutation noise. Projection fitting uses 80,697 auxiliary people, including the reader's earlier validation sample. This excludes the 4,248 reference people used for scaling. It uses neither the development patients nor their scores. We try the same decreasing sequence of penalties until all three readers produce 80 directions. The first successful penalty is 0.15 in both modes.
* **How local language enters.** Keep the standard 64 features from a model that used historical trial responses. In separate conditions use [64 vocabulary features](pfn_unlabeled_words_2026-12-19.md) learned locally by normalizing word counts relative to the background corpus. Only the combination of pretreatment training, word orientation and this unsupervised local representation removes trial responses from the entire representation stage. The treatment estimator itself still has the same previously fitted weights.

The [historical archive](../scripts/estimator_lab/reader_archive.py) stores raw patient feature vectors in a checked row order. The [projection code](../scripts/estimator_lab/align_readers.py) consumes only those features and the indicated source of associations. These changes of basis can alter the subspace as well as its orientation. Only the rotation intervention is guaranteed to keep all information.

### What the diagnostic can read

Each entry is the mean R² among query patients, measuring how well separate regressions trained with context labels can reconstruct known quantities. The lab interaction involves creatinine and performance status. The final column uses a cancer-specific finding, volume of documentation and hemoglobin. We apply the same interaction function to the reconstructed measurements. The clinical variables and corresponding functions are used only for this diagnostic.

| Training | Orientation | Local words | Common measurements | Cancer-specific findings | Lab pair | Three factors |
|---|---|---|---:|---:|---:|---:|
| Trials | Trials | Standard | .78 | .69 | .85 | .60 |
| Trials | Words | Standard | .71 | .67 | .59 | .55 |
| Paired records | Trials | Standard | .56 | .63 | .33 | .50 |
| Paired records | Words | Standard | .54 | .63 | .32 | .47 |
| Both | Trials | Standard | .77 | .69 | .85 | .59 |
| Both | Words | Standard | .70 | .67 | .61 | .54 |
| Trials | Words | Unsupervised | .70 | .51 | .58 | .37 |
| Paired records | Words | Unsupervised | .51 | .44 | .26 | .43 |

Richer clinical supervision in the original reader had a substantial advantage for the lab pair. Associations with word frequency alone poorly identified the corresponding directions. This pattern can differ in [other embedding geometries](pfn_estimator_anchor_budget_2026-12-19.md).

## Reproduction

Use the stored features from the [reader study](pfn_representation_study_2026-12-19.md), the larger reader and the [two readers trained using paired histories](pfn_cross_record_learning_2026-12-19.md).

~~~bash
w=lab/reader_work
python -m scripts.estimator_lab.scramble_axes "$w/rotation"
python -m scripts.estimator_lab.reader_archive lab/neural/parallel/best.pt "$w/fixed_text/parallel.npz"
for name in no_trials joint_targets; do
    python -m scripts.estimator_lab.reader_archive "$w/$name/best.pt" "$w/fixed_text/$name.npz"
done
for mode in trial lexical; do
    python -m scripts.estimator_lab.align_readers fit "$mode" "$w/aligned"
    python -m scripts.estimator_lab.align_readers export "$mode" "$w/aligned"
done
python -m scripts.estimator_lab.reader_panel "$w/dev" {0..5} \
  --paths "$w"/{recorded,rotation}/develop lab/neural/dirPaired/values/develop \
  --views learned_fusion view_rotate{1,2,3}+view_local
~~~

For the column order and dense representation checks use the completed development records. Each marked study is paired with the three original rotation studies and the original aligned reader.

~~~bash
python -m scripts.estimator_lab.reader_panel "$w/dev" {0..5} --paths "$w/recorded/develop" \
  --views view_local+view_shared
python -m scripts.estimator_lab.blind_rotation "$w/marked" {0..5}
python -m scripts.estimator_lab.blind_rotation "$w/marked" {0..5} --report
~~~

## Do the coordinates change the treatment estimates?

Hold the local 64 measurements fixed at the standard version. Each cell below compares the same shared encoder with two projections of its patient vectors, first oriented by recurring words and then by observed responses in the separate historical trials. Each cell contains *word-based result → trial-based result*. The 30 conditions per endpoint share the same six development populations.

| Encoder supervision | Outcome | CATE error | ATE error | Arm error | Grouped arm error | Personalization gain |
|---|---|---:|---:|---:|---:|---:|
| Trials | Binary | 7.79 → 7.12 | 2.29 → 2.13 | 12.18 → 10.91 | 2.61 → 2.41 | 9.9 → 25.1% |
| | Continuous | .278 → .233 | .080 → .065 | .535 → .474 | .094 → .081 | 17.7 → 42.2% |
| | RMST | 9.01 → 7.77 | 2.14 → 1.81 | 10.80 → 9.57 | 2.56 → 2.45 | 23.9 → 43.3% |
| Paired records alone | Binary | 7.91 → 7.88 | 2.58 → 2.49 | 13.93 → 13.30 | 2.96 → 2.78 | 9.4 → 9.3% |
| | Continuous | .293 → .290 | .101 → .097 | .635 → .610 | .122 → .113 | 12.1 → 13.8% |
| | RMST | 9.66 → 9.38 | 2.63 → 2.36 | 12.48 → 11.99 | 2.97 → 2.75 | 14.2 → 18.1% |
| Both | Binary | 7.68 → 6.97 | 2.26 → 2.02 | 11.82 → 10.06 | 2.56 → 2.14 | 12.6 → 27.8% |
| | Continuous | .273 → .230 | .080 → .065 | .516 → .456 | .091 → .082 | 20.8 → 43.6% |
| | RMST | 9.00 → 7.68 | 2.05 → 1.68 | 10.50 → 9.02 | 2.59 → 2.32 | 23.7 → 44.3% |

Both arm columns pool squared errors for the two treatments before taking the square root. The grouped column first averages predictions and targets in groups defined by predicted arm outcome. The trial-based projection lowered pooled arm error in every population for each encoder and endpoint. With either trial-trained encoder, it also lowered CATE error in all six populations and all three endpoints. With the encoder trained on paired records alone, it lowered CATE error in four, five and six populations respectively. The last encoder has weaker representations of important features. A different orientation can only help to the extent that those features survive in the underlying vector.

This experiment also checks a nuisance explanation. Reversing the order of the shared and standard local columns changed none of the overall errors at the precision shown. Using a new projection on the trial-trained encoder is less effective than its original clinical projection on several outcomes. The role of orientation is clearer than the case for replacing the current projection. These comparisons can involve both information loss in a lower dimensional projection and changes of coordinates within that projection. The pure rotation experiment above holds information content fixed.

A [follow-up](pfn_trial_exposure_2026-12-19.md) tests how far the response budget for the projection can be reduced. To reproduce the comparisons use the standard and paired record exports described above, plus the [local phrase exports](pfn_unlabeled_words_2026-12-19.md).

~~~bash
w=lab/reader_work
panel=(python -m scripts.estimator_lab.reader_panel "$w/dev" {0..5})
methods=(view_{base,cold,multi}_{lexical,trial}+view_local
         view_{base,cold}_lexical+view_unlabeled_phrase view_local+view_shared)
"${panel[@]}" --paths "$w"/{recorded,foreground,aligned/trial/values,aligned/lexical/values}/develop \
    --views "${methods[@]}"
"${panel[@]}" --views learned_fusion "${methods[@]}" --report "$w/aligned/all"
~~~
