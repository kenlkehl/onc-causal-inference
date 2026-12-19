# Learned reader for dated measurements

This optional research model turns a set of numeric series for each patient into 64 features. It can be used on its own with the treatment estimator, or with the [learned text reader](../learned_history/README.md), structured covariates and embedding vectors. The [training and evaluation report](../../docs/pfn_estimator_series_2026-12-19.md) describes the evidence so far. Both readers were trained on synthetic records. Performance on real histories is unknown.

## Supplying the measurements

Use a mapping called `series` in each [context and query record](../../scripts/estimator_lab/README.md). Each key names a channel from [model.json](model.json). Each pair is a day relative to the treatment decision and an observed value. The following is an example query record. A context record would also have its actual treatment and response.

~~~json
{"id":"patient-17","series":{"lab|albumin|g/dL":[[-32,3.9],[-5,3.6]],"vital|weight_kg":[[-38,68.8],[-9,66.2]]},"notes":[{"day_from_index":-3,"text":"Back at work part time."}]}
~~~

* Use only data known before treatment. Day zero is valid only for a measurement made before the decision. Times and values must be finite numbers. Missing measurements are omitted.
* Match key names and units exactly. The reader accepts 90 channels. A recorded code or visit setting has value one. The reader ignores entries for unrecognized keys. A patient with no recognized entries, including a `null` series, gets missing coordinates. At least one measurement must be recognized in the context. Check the counts of matched and unrecognized events and people with missing histories in the output.
* Observations from a different hospital may use different codes, units or sampling schedules. A matching key alone does not establish that the values have the same interpretation. The model does no unit conversion or concept mapping. The independent [within-study trajectory method](../../docs/pfn_estimator_irregular_2026-12-19.md) can work with new channel names.

## Prediction

From the repository root, for example, use the following with a binary endpoint. Omit notes for every patient to use the numerical streams alone. The command reads any supplied covariates and appends the text and time information before a trailing embedding, if present.

~~~bash
python -m scripts.estimator_lab.predict research_models/learned_history \
    context.jsonl query.jsonl predictions.json --endpoint binary \
    --series-model research_models/learned_series
~~~

In Python, use the same inference interface.

~~~python
from oci.note_learning.inference import load
from oci.trajectory_learning.inference import attach

model = attach(load("research_models/learned_history"), "research_models/learned_series")
result = model.predict(
    series=context_series, query_series=query_series, notes=context_notes, query_notes=query_notes,
    treatment=treatment, y=observed_response, endpoint="binary", diagnostics=True,
)
~~~

The outputs are estimated conditional means under treatment zero and one, their difference and the average of those differences in the supplied query population. The usual assumptions for exchangeability, consistent treatment definitions and treatment support apply. For restricted mean survival time the interpretation also depends on follow-up. No treatment recommendation follows from these predictions.
