# Can a network learn which measurements to combine?

A single short sequence in a note can be evidence about an underlying characteristic. Other sequences in the same history can reinforce that evidence or suggest a different interpretation. This experiment tests whether a neural network can learn how to combine them. It uses no hand-written clinical phrases or feature definitions.

## Inputs to the learned combiner

Start with the [additional language measurements](pfn_estimator_additional_2026-12-19.md). These learn how to combine frequency, presence and timing for each local vocabulary unit. Use pivoted QR to find 240 measurements that bring in new directions of variation. For each of those anchors, find the 39 other measurements with the strongest absolute correlations in the study. Orient their signs to agree with the anchor.

The [network](../oci/learned_axes/attention.py) takes the distribution of each measurement across people and the correlations in this group of 40 measurements. It has four attention heads. A measurement can send information to the others through the correlation matrix. All groups use the same weights. Training labels, token identity, patient identifiers, clinical variable names and disease type are absent from these inputs.

For an anchor $u$ of variance one, let $v$ be the proposed weighted sum of neighbors after projecting out $u$. Consider

$$
z = u + \frac{L v}{\sqrt{L^2+\operatorname{Var}(v)}}.
$$

The model returns $z$ standardized to variance one. Its correlation with $u$ is at least $1/\sqrt{1+L^2}$, or .80 at the chosen $L=.75$. This leaves room to combine evidence and limits how far each feature can move toward the same easy prediction. It still allows substantial duplication.

## Training signal

We use a [different series of randomized studies](../scripts/estimator_lab/population_trials.py) from the ones that taught the network which input measurements tend to be useful. These studies can use the same auxiliary patients. The goal is to learn from correlations with **observed outcomes** after accounting for what a shared text model already knows. There is one factual observation per patient per trial, with 1,024 separate synthetic trials per auxiliary cohort. Reusing each history under many interventions is a feature of synthetic training.

For each neighborhood matrix $N$ with one row per patient, precompute the covariance $C=N^\top N/n$ and two symmetric matrices $H_k=N^\top G_k N$. Here $G_k$ are the [pair-deletion forms](../oci/learned_axes/target.py) for the midpoint and treatment contrast. They leave both patients in each pair out of the regressions on shared features. Given a direction with weights $b$, the model maximizes

$$
\frac{b^\top (H_1+2H_2)b}{b^\top C b}
$$

averaged over neighborhoods, with cohort-specific normalization by the average absolute value of the two anchor scores. The denominator is one after standardization. This rewards association across trials, which can include proxy measurements. Accuracy of individual treatment differences requires separate testing. Sixteen auxiliary populations contribute to training and five to validation. The network sees no observations from the six development cancers until its weights are fixed.

## How much survives in a new cancer?

Add 160 local measurements to the same [64 shared axes](pfn_estimator_correlated_2026-12-19.md). Compare with the same number of [smoothed local measurements](../oci/note_learning/volume.py) using kernel ridge. The same inference data are available to both models. For each comparison below, a **separate diagnostic** gets the simulation's recorded features on the context patients and tries to reconstruct them on 512 new patients. It supplies no features to downstream prediction. Numbers are averages over six development cancer cohorts.

| Diagnostic, held-patient $R^2$ | Ridge | Attention |
|---|---:|---:|
| Shared characteristics, usual wording | .623 | .616 |
| Cancer-specific characteristics, usual wording | .790 | .782 |
| Shared characteristics, indirect clues | .625 | .618 |
| Cancer-specific characteristics, indirect clues | .090 | .094 |
| One coordinate per component of the three-way term, usual wording | .270 | .244 |
| One coordinate per component of the three-way term, indirect clues | .053 | .037 |

The neural network improved its validation objective considerably over the raw anchors. At 160 local coordinates it brought little benefit over ordinary smoothing. Its largest weakness, like the simpler reader's, is the loss of information about the cancer-specific findings when the writer's prescribed sentences are deleted. The procedure that deletes those sentences can also remove evidence that no remaining text contains.

### Did the treatment estimates improve?

The comparison uses the breast and liver development charts, 4,096 context patients, 512 query patients, and five effect mechanisms per endpoint in each population. Both readers use 64 shared measurements. The table compares 160 local measurements with and without the learned attention network. Each pair compares **smoothing / attention**. Percentages measure the reduction in squared error of differences between patients relative to a constant treatment effect. ATE and arm errors are root mean squares on the usual scale for each endpoint.

| Outcome | Gain, usual wording | Gain, indirect clues | ATE error, usual | Arm error, usual |
|---|---:|---:|---:|---:|
| Binary | 23.0 / 23.7% | 3.9 / 7.2% | 2.23 / 2.17 | 11.92 / 11.48 |
| Continuous | 33.8 / 32.9% | 8.2 / 12.4% | .07 / .07 | .53 / .53 |
| RMST | 37.1 / 41.1% | 22.0 / 24.2% | 1.59 / 1.52 | 10.52 / 10.23 |

Attention helped some individual scores on the two populations. Its largest gains with indirect clues were about four percentage points, much smaller than the loss from changing the wording. Other learned readers in the same development set obtained comparable results with fewer input columns. These ten studies per endpoint reuse patients, so they do not resolve small differences between approaches.

## Reproduction

Prepare the [factual panels and local measurements](pfn_estimator_additional_2026-12-19.md), including the population-specific trials, and the [shared projection](pfn_estimator_correlated_2026-12-19.md). Run from the artifact directory with this repository on the Python path.

~~~bash
python -m scripts.estimator_lab.graph_data lab/neural/geometry
python -m scripts.estimator_lab.graph_fit lab/neural/geometry lab/neural/graph --device cuda
python -m scripts.estimator_lab.graph_read lab/neural/graph {0..5} --groups develop indirect
python -m scripts.estimator_lab.neural_information lab/neural/graph_info {0..5} \
    --models graph --groups develop indirect --views learned_fusion
python -m scripts.estimator_lab.measurement_probe lab/probe_graph {0..5} \
    --readers graph/learned_fusion volumeadditive/learned_soft --groups develop indirect
~~~

The [tests](../tests/test_estimator_axes_attention.py) check the quadratic loss and its derivatives against direct patient calculations, verify agreement with the three-channel pair-deletion objective, and exercise collinear measurements, order invariance, save and reload and separate scoring of patient subsets.
