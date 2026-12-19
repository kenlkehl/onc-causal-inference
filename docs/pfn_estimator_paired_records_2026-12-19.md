# Learning from paired patient histories without treatment labels

What can a network learn from clinical notes if all we show it about the patient is the rest of that person's pretreatment record?

For synthetic training patients we have **two views**. One consists of all dated notes after removing the repeated structured summary. The other consists of irregular laboratory, vital sign and patient-reported measurements, visit settings and codes. Both views end at the treatment decision. No treatment, outcome, clinical role label, simulated benefit, list of target concepts or disease equation is needed to train this reader. Each person supplies one paired example. The [data loader](../scripts/estimator_lab/paired_histories.py) uses identifiers only to align records and to keep groups of patients separate.

This is a test of representation learning. Once trained, a reader can work from notes alone, numeric records alone or both. Estimating treatment effects in a new study still requires treatment and outcome observations for context patients, plus identification assumptions.

## Why agreement between two records could help

Suppose a patient characteristic affects both a measurement over time and the language used in the notes. If the measurement varies even among people in the same cohort, the reader can learn aspects of that characteristic by recognizing which language goes with which measurements. For a feature visible in only one modality, this objective has no reason to reward learning it. A disease-specific finding in the notes is a natural example. A site-specific reporting pattern appearing in both modalities may also be informative to the training objective even if it has no causal role.

### An objective that does not require negative labels

In one cohort let $X$ be the notes and $Z$ the numeric history. Let $f(X)$ and $g(Z)$ be $d$-dimensional network outputs centered within the cohort. Use the score $s(x,z)=f(x)^\top g(z)$. Write $P$ for the joint law of matched histories and $Q=P_X P_Z$ for independent draws. The criterion minimized, before division by $d$, is

$$
 E_Q[s^2]-2 E_P[s]+\lambda\{E\|f\|^2+E\|g\|^2\}.
$$

There is a useful interpretation when the joint law has a square-integrable density ratio with respect to $Q$. Centering implies $E_Q s=0$. Up to a constant, the first two terms equal

$$
 E_Q[(s-(dP/dQ-1))^2].
$$

Thus matching histories rewards approximating the part of the relationship that distinguishes a real pair from two unrelated patients. There is a reason to penalize overconfident matches to unrelated people. Without the squared term, scaling up a useful representation could improve the nominal objective indefinitely.

For one population and unrestricted square-integrable functions, decompose the centered ratio into orthonormal left and right functions with singular values $\rho_j$. For a rank-one product $a u(x)v(z)$ of unit functions, the smallest combined squared norms of its factors equal $2|a|$, by balancing the scales. More generally the infimum over all factorizations is twice the sum of the singular values. One direction follows by choosing balanced singular factors. For the other, pair a factorization with its left and right singular functions and apply Cauchy–Schwarz and the arithmetic–geometric mean inequality to each column. The optimal unrestricted rank-$d$ score uses the strongest $d$ singular functions with coefficients $(\rho_j-\lambda)_+$. This idealization explains the criterion. Finite networks sharing weights across cohorts and records with exactly matching values need not satisfy it. In particular, there is no guarantee of a unique clinical interpretation of a coordinate.

### Avoiding an easy shortcut in a small batch

The first term is $\operatorname{tr}(\operatorname{Cov}(f)\operatorname{Cov}(g))$. Estimating both covariances on the same people and taking their product reuses the very pairing the independent term is intended to break. A noisy estimate can obscure the dependence signal.

Take four different people $i,j,k,l$ sampled from the same population. Then

$$
 E\frac{[(f_i-f_j)^\top(g_k-g_l)]^2}{4}
 =\operatorname{tr}(\operatorname{Cov}(f)\operatorname{Cov}(g)).
$$

The two differences are independent and their second moments are twice the corresponding covariances. In the agreement term the differences instead use the **same two** patients. This cancels all cohort means and gives twice the covariance between matched features. Under independent sampling within each cohort this yields an unbiased loss estimate for fixed weights.

The [implementation](../oci/paired_records/spectrum.py) averages over all distinct quadruples without constructing them. For centered output matrices set $S=FG^\top$, $A=\|S\|_F^2$, $B=n\|\operatorname{diag}(S)\|^2+A$. The average over disjoint pairs equals

$$
 \frac{n A - B - (B-(\operatorname{tr} S)^2-\operatorname{tr}(S^2))/(n-2)}
 {n(n-1)(n-3)}.
$$

To obtain this expression, fix the first pair and form the sample covariance of the second view after deleting those two rows. The $B$ term subtracts the two deleted contributions. The division by $n-2$ accounts for re-centering the remaining rows. All the contractions can be computed with feature cross-products. The [tests](../tests/test_estimator_paired_records.py) enumerate all quadruples in small samples and compare both the value and the gradient. This unbiased estimate can be negative on individual batches.

## Experiment

Train both encoders from scratch. The [text encoder](pfn_estimator_sequence_2026-12-19.md) consumes learned subword IDs, note boundaries and dates. The [numeric encoder](pfn_estimator_series_2026-12-19.md) consumes dates and numeric measurements keyed by type and unit. Each encoder computes 128 hidden features and a linear mapping to 64 paired features. Use the same unsupervised criterion with $\lambda=.05$ for model selection on 8,494 other people in the auxiliary cohorts. The 72,203 training patients and 4,248 additional reference patients are disjoint from that selection set. The two readers use fresh weights. They share a vocabulary and the data layout with supervised comparisons.

The criterion learns from same-person associations, including timing and formatting habits. It does not establish that the measurements fully capture prognostic differences, that they are causally relevant or that comparing patients conditional on them removes confounding.

### Choosing coordinates without trial labels

A joint rotation of both learned embeddings leaves the matching score unchanged. The treatment model can be sensitive to the chosen coordinates because it looks for simple interactions among them. The [frozen reader](../scripts/estimator_lab/paired_read.py) therefore also tries an ordering learned from the per-channel states of the time network, before that network combines measurements from different channels.

Use only the training patients to estimate this transformation. Center the hidden vectors within disease cohorts. Whiten one view and calculate its cross-covariances with all varying per-channel outputs from the numeric stream. Approximate these association vectors by sparse combinations of 48 unit directions. The [dictionary fit](../oci/note_learning/correlated.py) is the same for both modalities. It uses a penalty of .23. The transformation for text then operates on a new patient's text vector alone. Reading that patient's numeric measurements is optional.

The evaluation includes the raw 64-dimensional vectors, these 48-dimensional projections and a concatenation of the two projections. We will compare treatment estimates from the projected notes and from the concatenation on six development cancers. We keep the treatment estimator fixed at its supervised weights throughout. Only the reader here is free of treatment labels.

## Reproduction

Prepare the tokenized [histories](pfn_estimator_sequence_2026-12-19.md) and the two partitions of [time-series data](pfn_estimator_series_2026-12-19.md). Neither randomized trial files nor a supervised checkpoint are inputs to the following first two commands. Clinical targets are used by the subsequent diagnostics only.

~~~bash
python -u -m scripts.estimator_lab.paired_fit lab/paired_views/contrast
python -u -m scripts.estimator_lab.paired_read lab/paired_views/contrast/best.pt lab/neural/pairedRecords {0..5} --bf16
python -u -m scripts.estimator_lab.neural_information lab/neural/pairedRecords_probe {0..5} --models pairedRecords --groups develop indirect --views learned_raw learned_numeric learned_text learned_series learned_fusion
python -u -m scripts.estimator_lab.measurement_probe lab/measurement_probe/pairedRecords {0..5} --readers pairedRecords/learned_raw pairedRecords/learned_text pairedRecords/learned_series pairedRecords/learned_fusion
~~~

Use a fresh experimental artifact directory. Each file pairs the clinical record ID with its two histories. The loaders verify identity even when the text cache and the measurement table are in different orders.
