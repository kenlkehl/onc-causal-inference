# Learning measurements when full sentences rarely recur

Take a patient who says they arrange visits around the last bus. Another talks about missing the evening shuttle. The reader has no variable called “transportation.” It could learn a pattern if these statements or related ones tend to go together in records. Will the measurement survive other details that make each statement sound different?

## What counts as signal?

I repeated the [indirect observation study](pfn_estimator_reports_2026-12-19.md) with 4,096 context patients and 512 query patients per population. For every short statement the simulator adds independent incidental language at the beginning and end, chosen from twelve possibilities each. This yields 41,472 possible strings. The largest available dictionary of complete statements occurring in at least 2% of context patients was empty in each of the twelve main studies. Each patient has an independent choice of surroundings for each statement. The reader receives no dictionary, explanation of which wording varies, number of distinct features, grouping or label.

For scoring only, calculate the best estimate of each of eight unobserved circumstances given the reports a patient provided. The simulator knows how often each report occurs in each circumstance. There is irreducible uncertainty because clues may be noisy or missing. Match learned dimensions to the ideal measurements using context patients and evaluate on new patients. Scores here are average **squared correlations**, with zero for missing dimensions. Squaring also rewards an inverted measurement. Check the signed correlations when wording changes. High measurement scores still leave open whether treatment effects can be estimated.

## Finding the reusable part

For a string of words $w$, let $p(w)$ be the fraction of context patients whose notes contain it and $q(w)$ the fraction of their distinct short statements that contain it. Each patient contributes one copy of each of their statements. Consider spans of two to twelve words with $p(w)\geq .02$. For each sentence retain the span with the largest positive value of

$$
 |w|^2 (1-p(w))
 \left[\min_{u v=w}\log\frac{q(w)}{q(u)q(v)}\right]_+ .
$$

The minimum is over splits into two contiguous nonempty parts. If a stock preamble and a particular report occur independently, the split between them has a log ratio close to zero. A long string gets little credit if it is easy to separate at any one boundary. This is a heuristic. The same words can also occur in other positions and chance counts fluctuate. Length and frequency alone rewarded coincidental extensions.

The [reader](../oci/estimator_lab/spans.py) learns a vocabulary from these phrases and searches for groups of alternatives and patterns of co-occurrence. The default fragment option looks for reports with alternatives. An optional frozen language model can connect new wording to the learned vocabulary. For unfamiliar statements, the reader can first remove common prefixes and suffixes identified around at least eight different context phrases. The whole procedure can fail if a qualifier changes what the words mean. For example an isolated phrase may lose the negation that precedes it.

## Can sentence embeddings do this directly?

We also tried to estimate measurements without matching words. Write the vector for report $j$ as $X_j$, zero for an absent report. A language encoder can supply each nonzero vector. The observed total is $U=\sum_j X_j$. Suppose the reports are conditionally independent given a centered vector of hidden factors $H$ with covariance $\Sigma$ and write $E[X_j\mid H]=b_j+A_jH$. Define $A=\sum_j A_j$. Then

$$
\operatorname{Cov}(U)-\sum_j E[X_j X_j^\top]
= A\Sigma A^\top-\sum_j\left(A_j\Sigma A_j^\top + b_j b_j^\top\right).
$$

To verify, apply the conditional variance formula to the sum and to each report. The sums of the conditional variances cancel. Both terms on the left can be estimated from bags of vectors without knowing which report corresponds to which question. The positive subspace has dimension at most the rank of $A\Sigma A^\top$, since any vector orthogonal to its range has a nonpositive quadratic form. This does not identify the individual factors or guarantee that the relevant ones are recovered. Writing habits can also generate positive directions.

The [spectral estimator](../oci/estimator_lab/sentence_spectrum.py) regularizes and whitens the second term on the left, estimates excess variation in the total, compares with a shuffled version preserving total mentions per patient and per statement, and rotates the selected subspace to simplify the loadings. The [clustering estimator](../oci/estimator_lab/quantize.py) learns a set of prototypes in language space and uses their patient-level presence to learn latent groups. Both use the small frozen encoder. No provided list of meanings enters either fit.

## Three development populations

| Study | Spectrum | Clusters | Frequent phrases, length only | Frequent phrases with split criterion |
|---|---:|---:|---:|---:|
| Weaker clues, mixed styles | .352 | .513 | .166 | .986 |
| Weaker clues, patient-specific style | .203 | .461 | .075 | .964 |
| Stronger clues, mixed styles | .795 | — | .682 | .999 |

These compare new patients with familiar core wording. I varied regularization and matching thresholds on these examples. The table uses spectral regularization 0.5 with a bounded readout, automatic cluster matching with cosine threshold 0.56, and the lexical alternatives filter. I did not run the third clustering case. With different core wording the spectrum scores were .112, .102 and .284. Cluster matching scored .222 and .140 in the first two. The phrase reader alone recovered no variation when every core sentence was rewritten.

The exact structure in this test favors the phrase method. Its success here depends on parts of statements recurring. If observations are never described twice with the same words, a method that works directly with continuous signals remains attractive.

## What happened in twelve additional populations?

In all twelve, the procedure found twelve common ways of beginning and ending statements and 192 eligible phrases. These numbers are consequences of how the diagnostic was written. The patient population, clinical states, incidental text and reporting rates vary across replications. All replications share the underlying phrases.

| Alignment for a new patient | Familiar core | Unfamiliar core | Signed correlation with unfamiliar core | Squared correlation with actual hidden state, unfamiliar core |
|---|---:|---:|---:|---:|
| Literal phrases | .992 | .000 | .000 | .000 |
| Qwen3-Embedding-0.6B | .992 | .567 | .729 | .363 |
| Qwen3-Embedding-8B | .992 | .816 | .902 | .521 |

The first two columns compare the learned measurements with the ideal estimates available from the reports. Against the underlying states themselves, even the familiar version reaches only .633. The latter is a separate and harder target. Switching the language model improves transfer without naming any clinical features. For example, a clinical record containing no clue about a latent circumstance still has no such clue after embedding.

This test does not require associating the statements with the right part of a long clinical history. The [full-chart study](pfn_estimator_reports_2026-12-19.md) examines that additional difficulty.

## Reproduction

Use the model directory and language encoders from the [prediction guide](../scripts/estimator_lab/README.md). The intervention belongs to the test generator. The procedure used at prediction has no access to it.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.estimator_lab.incidental "$QWEN" lab/prose/varied.npz
python -m scripts.estimator_lab.spectrum_dev lab/prose/varied.npz lab/prose/spectral_varied.csv 0 3 2 --grid .05 .5 2 10 --vary
python -m scripts.estimator_lab.quantize_dev lab/prose/varied.npz lab/prose/quantize_fixed.csv 0 3 --grid .56 .4 .68
python -m scripts.estimator_lab.span_dev lab/prose/fragment_range.csv 0 3 2 --length-only
python -m scripts.estimator_lab.span_dev lab/prose/coherent_range.csv 0 3 2
p=lab/prose/pieces
python -m scripts.estimator_lab.fragment_panel "$p" {6..17}
python -m scripts.estimator_lab.fragment_panel "$p" {6..17} --encode "$QWEN" --out "$p/small.npz"
python -m scripts.estimator_lab.fragment_panel "$p" {6..17} --encode "$QWEN8" --out "$p/large.npz"
python -m scripts.estimator_lab.fragment_panel "$p" {6..17} --models "$p/small.npz" "$p/large.npz" --out "$p/results.csv"
python -m pytest -q tests/test_estimator_fragments.py
~~~

The language cache uses isolated text strings only. Fitting for any one cohort uses its context alone. A small vocabulary in which nearly all terms carry a common signal can break a sparsity filter that estimates noise using the median loading. If that filter drops every measurement, these two experimental readers allow a leading component with at least three substantial contributors and eigenvalue exceeding twice the shuffled reference. This can also recover a shared style or template.
