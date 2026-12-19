# Which patient features can we learn from text without any treatment outcomes?

December 19, 2026 · Six development cohorts · [Research design](pfn_representation_study_2026-12-19.md)

Two ideas gave different answers. A description that recurs across notes can be a stable patient measurement. A description that varies much more between patients here than in the historical corpus can reflect something specific to the new disease. Neither property implies relevance for treatment.

## Repeated language

For each word fragment let a note record whether it occurs at least once. Each patient contributes the mean of those indicators over their notes. A patient with two notes and another with twenty can have the same estimated rate but very different measurement uncertainty.

Write $x_{ij}$ for the vector of indicators in document $j$ of person $i$, $m_i$ for that person's document count, $f_i$ for their average and $S_i$ for the usual within-person sample covariance. Let $B$ be the sample covariance of $f_i$ across patients. A [correction](../oci/representation_lab/repeated.py) subtracts $W=n^{-1}\sum_i S_i/m_i$.

There is a useful identity. $B-W$ equals

$$
\frac{1}{n}\sum_i \frac{\sum_{j\ne k} x_{ij}x_{ik}^\top}{m_i(m_i-1)}
-\frac{\sum_{i\ne l} f_i f_l^\top}{n(n-1)} .
$$

Thus a pattern has to be reproducible across different notes to receive credit on the first term. One can check this by expanding $S_i$. The [unit tests](../tests/test_repeated_reader.py) also compare the calculation with literal enumeration of distinct note and patient pairs. With independent, identically distributed notes conditional on the person and the number of notes, on a fixed measurement scale, this correction estimates covariance of the patient means without the within-person sampling contribution. Real records can have systematic changes, near-duplicate entries and distinct roles for individual documents.

For each cohort we used standardized rates of the 12,637 vocabulary entries, with a small variance floor and a rank-256 approximation. Compute $B$ and $W$ in that space using patients with at least two notes. Use the top generalized eigenvectors of $(B-W,B+.12 I)$, whiten and rotate the resulting directions using a log-cosh contrast. Compare to exactly the same procedure with $W=0$. Estimating the subspace on the same sample means the population argument does not eliminate finite-sample selection error. The fit uses only the 4,096 context histories in each cohort.

## Language that stands out from the historical corpus

Learn a new vocabulary of adjacent fragments from the context notes, preserving note boundaries. Look up the historical variance of log counts for each expression, using aggregate statistics from 24,383 auxiliary people. Use 0 for an expression absent from this reference. Divide the locally centered log counts by the square root of this variance plus .01, then extract the leading 64 directions. This approach can favor distinctive words that are documented once. It can also favor the habits of a writer. A phrase can be absent from the historical vocabulary simply because it was split into different units.

The [two coordinate systems](../oci/representation_lab/local_contrast.py) use exactly the same whitened subspace. The first rotates the patient scores using log-cosh. The second favors sparse associations of the coordinates with individual expressions, using fourth moments of the expression loadings. A [test](../tests/test_local_contrast.py) verifies that the two rotations preserve all inner products between patients. The measures differ from the recurrent-word design in more than one way, including how we represent words. Only the comparison of rotations within a given reader isolates orientation.

## What a separate diagnostic could recover

All measurements below use the same six development cohorts. For each, a separate regression learned from the context patients to predict documented findings among 512 new patients. Data on which finding was being measured entered only that diagnostic. The last two columns concern an interaction between a cancer finding, note frequency and hemoglobin. We compare reconstruction using a single coordinate for each factor with ridge reconstruction using all features for each. In both cases the diagnostic applies the same saturating function to the product of the reconstructed factors that the simulator uses for the true factors. Each entry is a mean held-patient R².

| Features | Shared findings | Cancer-specific findings | Interaction using one coordinate per factor | Interaction using all coordinates |
|---|---:|---:|---:|---:|
| 144 ordinary principal directions from note frequencies | .42 | .06 | −.002 | −.102 |
| 144 directions emphasizing recurrence | .36 | .04 | −.004 | −.100 |
| 80 supervised shared features and 64 ordinary directions | .77 | .30 | .098 | .151 |
| 80 supervised shared features and 64 recurrence directions | .77 | .29 | .098 | .170 |
| Same 80 and 64 background-adjusted directions rotated by patients | .77 | .55 | .222 | .530 |
| Same 80 and 64 background-adjusted directions rotated by phrases | .77 | .55 | .339 | .530 |
| Same 80 and 64 from the supervised local model | .78 | .69 | .336 | .601 |

The first two rows are free of historical treatment labels throughout the reader. Rows combining the 80 shared features with a new local map use historical randomized outcomes for those 80 features. The last row also uses them to teach the model which local patterns tend to matter.

Recurrence reduced mean recoverability of shared findings. This is a poor basis for replacing the existing reader. For the background-adjusted directions, a rotation changed how much of the three-way signal could be represented by three coordinates, while leaving the all-coordinate reconstruction essentially unchanged. This supports testing the choice of coordinates on actual treatment predictions. It is not evidence that the model would independently identify the interaction in a particular study.

### Reproduction

Prepare the same [tokenized notes](pfn_estimator_sequence_2026-12-19.md), study vocabularies and [historical reference](pfn_estimator_population_2026-12-19.md) used for the larger text reader. The following commands produce the measurements. The [diagnostic driver](../scripts/estimator_lab/reader_panel.py) accepts each directory together with the existing shared and local measurements and the option `--probes`.

~~~bash
python -m scripts.estimator_lab.repeated lab/reader_work/recurrence {0..5}
python -m scripts.estimator_lab.local_contrast lab/reader_work/foreground {0..5}
~~~
