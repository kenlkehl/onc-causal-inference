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
