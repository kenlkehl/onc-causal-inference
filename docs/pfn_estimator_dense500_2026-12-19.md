# Can a treatment estimator use a very wide distributed representation?

A representation with 500 coordinates may encode fewer underlying quantities. The same distinction matters when a word encoder maps multiple properties of the record into a long vector. It is tempting to keep the directions accounting for most of the variation. A treatment modifier can lie entirely outside that subspace. This test puts both cases in the same experiment.

## What the model gets

Use `--embedded 500` to identify the trailing 500 columns of the supplied table as a distributed representation. Without explicit rank selection, all estimable directions go to the study model. That can be expensive. For example, in a context of 20,000 patients, a single third-order calculation involving a full-rank block of 500 columns can temporarily require about 12.4 GiB just for the products in one fit on two thirds of the data. The number of products grows as the **square of the width** times the patient count, and another intermediate array grows as the cube of the width.

The optional `--embedding-rank auto` setting or `embedding_rank="auto"` in Python uses the context vectors to estimate how many directions stand out from the background. Alternatively supply a positive integer to request that many leading directions. Use complete vectors or mark a whole vector as missing. The rank choice applies only to the supplied embedding. It leaves the ordinary table, internal text reader and time-series summaries alone. The procedure does not check that discarded directions are irrelevant to the outcome.

## How automatic rank selection works

Use two disjoint groups of context patients. Estimate principal axes from the centered embedding in the first group. Measure the variance along each axis in the second group. Let $m$ be the size of the second group, $d$ the available number of orthogonal axes, and $k$ the smaller of 32 and $\lfloor d/3\rfloor$. Compare each of the first $d-k$ projected variances with the **mean** variance along the final $k$ directions.

Under a working null of independent complete spherical Gaussian rows, condition on the first group. The held-out projections are independent normals of equal variance. Subtracting each column mean leaves $m-1$ independent standardized components per column. The ratio for one tested direction is therefore a ratio of independent normalized sums of squares with $m-1$ and $k(m-1)$ degrees of freedom. Select ratios exceeding the $1-0.05/(d-k)$ quantile of this $F$ distribution. The union bound gives a probability of at most 5% of selecting anything under that global null. A small numerical tolerance can remove additional directions.

[The implementation](../oci/estimator_lab/embedding.py) counts the qualifying directions, then refits that many leading principal components using **all context vectors**. No query vectors, treatment labels, outcomes or hidden axes enter the rank choice. If none separate, the automatic option gives an explicit diagnostic. Choosing a fixed rank makes it possible to investigate sensitivity. The model still needs to learn which directions matter and how they interact.

Only the global noise calculation has that 5% interpretation. Neural embeddings can have nonspherical noise, heavy tails and correlated dimensions due to author or site. A high-variance direction may principally encode who wrote the note. Conversely, a single decisive phrase can affect a low-variance direction. The procedure can preserve a subspace while leaving the rotation within it unidentified. See [interaction geometry](pfn_estimator_geometry_2026-12-18.md) for an example of why that matters.

## Stress test

[Generate 32 populations](../scripts/estimator_lab/dense500.py) with 5,000 or 20,000 context patients, 512 new patients and exactly 500 inputs. Cross two independent draws with two sample sizes, 16 or 40 high-variance directions, binary-like or Gaussian measurements in those directions, and randomized or observational treatment. Generate a null, a constant nonzero benefit, one-, two- and three-way interactions, and a separate single modifier outside the high-variance subspace. Score binary, continuous and restricted survival outcomes. This gives 576 study cases and two input conditions. Within one population, the studies reuse observations.

* **Measured** gives the estimator all 500 original columns with the order scrambled and no indication of the relevant ones.
* **Rotated** multiplies the whole matrix by a random orthogonal transformation, then applies automatic rank selection and the same study model with the retained components labeled as a dense block.

The input matrices before compression contain identical information. The comparison includes the effect of rotation, rank selection, and the downstream treatment of a dense block. The dominant signal is favorable by design in five of six conditions. In the sixth, it is known to the evaluator that the relevant treatment modifier varies entirely in the background. We never give its identity to the estimator. Assigning this extra test equal weight is a stress choice, with no claim about the prevalence of such a modifier in clinical notes.

## Reproduction

Use the same environment, frozen weights and single-threaded numerical library settings as for the other development studies. The test is CPU intensive. Separate workers with disjoint part numbers can share the cache. For a single worker use the following.

~~~bash
python -m scripts.estimator_lab.banks 0 --broad --panel dense500 --blocks 32 --parts 1
python -m scripts.estimator_lab.banks --broad --panel dense500 --blocks 32 --weights "$MODEL/regression.npz" --out lab/dense500_bfull
python -m scripts.estimator_lab.dense500 regression
~~~

## Results on the 32 populations

The rank selection rule retained 16 or 17 of 500 dimensions in populations with 16 concentrated directions, and 40 to 42 in those with 40. Those retained directions explained 21% and 41% of the original variance on average. The criterion can locate a high-variance subspace without identifying the true variables within it.

The following results include the low-variance modifier challenge. There are 192 conditions per endpoint and representation. Errors for the patient contrast, its average and each arm are in percentage points of risk, outcome noise standard deviations and percentage points of the RMST horizon respectively. Arm error pools both arms. Calibration compares the predicted and true means in groups defined by predicted value, within study and treatment arm.

| Endpoint | Input | Patient effect | Average effect | Arm error | Calibration 0 / 1 | Gain |
|---|---|---:|---:|---:|---:|---:|
| Binary | Measured | 3.61 | 1.42 | 3.07 | 1.53 / 1.52 | 87.1% |
| | Rotated and compressed | 7.27 | 2.10 | 5.81 | 2.07 / 2.09 | 43.1% |
| Continuous | Measured | .114 | .057 | .092 | .041 / .039 | 95.5% |
| | Rotated and compressed | .335 | .093 | .260 | .084 / .082 | 51.5% |
| RMST | Measured | 2.80 | 1.17 | 2.50 | 1.18 / 1.17 | 87.4% |
| | Rotated and compressed | 5.69 | 1.72 | 4.59 | 1.69 / 1.68 | 42.7% |

**There were two different failures.** First, the algorithm effectively lost the modifier outside the concentrated subspace. It recovered essentially none of this variation in either type of rotated population. When the same coordinates were directly presented, the gains in that challenge ranged from 86% to 97% depending on source type and endpoint. A high-variance compression rule is risky when a real clinical factor might be a small component of an embedding.

Second, the density of the original measurements mattered even for modifiers in the high-variance subspace. Each entry below gives the gain for one-, two- and three-variable effects after rotation and compression. In each case we generated the effect from products of signs. A sign-like measurement is a noisy binary measurement. The other source is a continuous normal variable. Each cell pools 16 synthetic populations.

| Outcome | Sign-like, one / two / three | Normal, one / two / three |
|---|---:|---:|
| Binary | 93.0% / 96.7% / 93.6% | 46.5% / 20.1% / −.2% |
| Continuous | 97.1% / 99.8% / 99.7% | 61.3% / 40.1% / 12.8% |
| RMST | 94.1% / 97.5% / 90.3% | 41.0% / 16.6% / −.1% |

The estimator can use approximate independent component analysis to locate non-Gaussian factors. On an ideal whitened Gaussian vector, every orthogonal rotation has the same joint distribution. No search based only on that distribution can identify which set of axes generated the measurements. A fact about this experiment complicates the argument. The original measurements had **different variances**. Principal components can contain information about their directions before whitening. The probability of identifying them depends on the separation of their variances, sampling noise and the presence of other correlated features. Empirical whitening and a rotation for independent component analysis can discard useful orientation information. We will test that possibility with the original principal components as separate coordinates.

The high scores on directly presented triples also reflect how the signal was generated. The estimator includes sign products, these variables are fully observed and the variation is substantial. In the rotated normal binary triples the true within-study standard deviation was 11.01 points and the predictions varied by .41 points. The same patient-level function with a smaller effect, correlated factors or a different link could behave differently.
