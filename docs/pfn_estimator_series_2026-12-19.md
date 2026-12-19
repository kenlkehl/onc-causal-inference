# What do pretreatment measurements add to clinical notes?

The notes and the numerical record of one patient can contain overlapping information. Blood measurements and visits can make a patient's condition and changes over time easier to reconstruct, while important clues about a particular cancer can reside only in the notes. This experiment tests the two views separately and together.

## Inputs and training

The [exporter](../scripts/estimator_lab/series_inputs.py) links each pretreatment laboratory result, vital sign, patient-reported observation, visit setting and encounter code to a patient and a day. It translates the supplied schema, including units where available. It makes no selections based on the clinical meaning of a measurement. Only **synthetic Stream C training records** are used. In 21 auxiliary cohorts we used 49,078,537 observations from 84,945 patients, including 72,203 patients for learning, 8,494 for selecting the epoch and 4,248 for a reference sample. A channel needs records for at least 32 training people. This left 90 channels in the [released schema](../research_models/learned_series/model.json).

### The representation

1. For a measurement, take its standardized value and its time before the index. The [input transform](../oci/trajectory_learning/panel.py) uses an inverse hyperbolic sine to limit extreme values and a second time coordinate based on the log of elapsed days. All scales are estimated on the training participants. A setting or code is recorded as a value of one at its date.
2. A [network shared across channels](../oci/trajectory_learning/encoder.py) maps a time and value to twelve pairs of weights and values. Each weight is positive. Within one patient and channel, pool weighted means, weighted variances and total weights. Thus a learned summary can distinguish a single result from a sustained pattern, and it can respond to dates. Order of entry in the file is immaterial.
3. A second shared network learns six numbers per channel. An absent channel has six zeros. A network across channels produces 128 patient features. A training head predicts 96 [reproducible directions from independent randomized simulations](pfn_estimator_parallel_2026-12-19.md). The fitting loss compares patient pairs from the same cohort. No list of causal roles or true treatment effects enters the model. At the end of 28 epochs the loss was lower by .434 per target on the held patients, in the units of squared standardized responses.
4. A [separate set of auxiliary trials](../scripts/estimator_lab/series_read.py) supplies associations used to learn 64 [correlated coordinates](pfn_estimator_correlated_2026-12-19.md). Their axes are fixed across studies. Compare this input, the 128 text features, or all 192 together. The treatment estimator and context responses are the same for each.

With this much synthetic supervision, the reader is exposed to far more questions about each auxiliary person than would typically be available in a real study. It can also learn site documentation practices. The number of synthetic trials is not a count of independent people. We address the role of response supervision in a [separate study of paired records](pfn_estimator_paired_records_2026-12-19.md).

## Can the features represent clinically meaningful differences?

For diagnosis only, a linear fit gets access to individual hidden measurements in 4,096 context patients and tries to reconstruct them for 512 other patients in each of six development cancers. This is a deliberately privileged measurement of information still accessible to a simple learner. The actual treatment model receives none of these extra labels. The table shows mean held-patient $R^2$ with the ordinary notes after removing the repeated structured summary.

| Inputs | General clinical measurements | Cancer-specific measurements |
|---|---:|---:|
| Notes | .631 | .624 |
| Time series | .664 | −.002 |
| Together | .854 | .620 |

A [second diagnostic](../scripts/estimator_lab/measurement_probe.py) gives the evaluator the individual factors of each effect. On mixed three-way effects, allowing the scorer one coordinate per factor improved reconstruction from .113 to .340 with both modalities. Allowing a linear combination for each improved it from .402 to .579. The analogous timing results were .445 to .667 and .460 to .707. There was little change for a new cancer-specific finding. A learner that has to discover *which* factors matter from assigned treatments and noisy outcomes may achieve much less.

## Reproduction

Use the auxiliary tokenizer, preprocessed training records and independent randomized trial files from the [parallel trial experiment](pfn_estimator_parallel_2026-12-19.md). Use the same compact text features in both arms of the input comparison.

~~~bash
for i in 0 1; do
    python -m scripts.estimator_lab.series_inputs "$CORPUS" lab/series/data --part "$i" --parts 2
done
python -u -m scripts.estimator_lab.series_fit lab/series/reader
python -u -m scripts.estimator_lab.series_read lab/series/reader/best.pt lab/neural/combinedSeries
python -u -m scripts.estimator_lab.neural_information lab/neural/combinedSeries_probe {0..5} --models combinedSeries --groups develop indirect --views learned_series learned_text learned_fusion
python -u -m scripts.estimator_lab.measurement_probe lab/measurement_probe/combinedSeries {0..5} --readers combinedSeries/learned_fusion combinedSeries/learned_text combinedSeries/learned_series
python -u -m scripts.estimator_lab.neural_panel lab/neural/combinedSeries/values lab/neural/combinedSeries/scores {0..5} --groups develop indirect --views learned_series learned_fusion learned_text --reference
python -u -m scripts.estimator_lab.neural_panel lab/neural/combinedSeries/values lab/neural/combinedSeries/scores {0..5} --groups develop indirect --views learned_series learned_fusion learned_text --reference --report lab/neural/combinedSeries/six
python -u -m scripts.estimator_lab.series_bundle lab/series/reader/best.pt lab/neural/combinedSeries/basis.npz research_models/learned_series
~~~

Use a fresh directory for packaging. The [inference guide](../research_models/learned_series/README.md) describes units, input validation and what to do with unavailable channels. The development text feature cache uses BF16 operations. In the packaged prediction code both learned readers use FP32.
