# Transporting a learned text model to six other cancer populations

This is a supplementary evaluation, added while the [original comparison](pfn_estimator_confirmation_2026-12-18.md) was running. It leaves its protocol and estimators intact. The new model was selected on development data. It has never trained on these cancer families. The original study outcomes were already generated. All matching here is deliberate. We are asking whether a learned representation can replace manual clinical text processing in otherwise identical studies.

## Choices before scoring the new reader

Use exactly the [portable 128-column reader](pfn_estimator_learned_inference_2026-12-19.md) with manifest digest `0e6df58eedc4e9ae72459f8945466d3f94b308990a03326c5d85a49a4eb43fdf`. Its local transformation for each condition is fitted on the context alone. Use FP32 for the sequence reader and the same weights for the treatment model as in the original comparison, whose identifier is `7b0b18963595732a18b6c45dc0378c7995232b072ac2c1fe5564e060c678ab96`.

For each of cervical cancer, glioma, kidney cancer, melanoma, prostate cancer and thyroid cancer use the original 4,096 context and 512 query patients in the same order. Score the following three pairs using the same treatment assignments, observed outcomes and query targets.

| Comparison | New reader | Original reader |
|---|---|---|
| Primary | Dated notes with the repeated structured summary removed | Same histories |
| Structured measurements | Same learned features with the eight routine table columns | Hybrid and the same eight columns |
| Indirect clues | Dated notes after the existing benchmark deletes sentences with requested disease wording | Same shorter histories |

The [input step](../scripts/estimator_lab/chart_sequences.py) reuses the benchmark programs for matching and preparing the documents. The deletion step has access to the writer's list of requested phrases. The learned reader never sees this list. The scoring program verifies the identities of the model, code and input features. Within each experiment, compare results with the original reader after checking paired studies. Also report the table alone. All of these comparisons use one shared treatment estimator.

For each pair, evaluate the same eight mechanisms by two assignments and three endpoints. This yields 288 study conditions for each observation setting. The order of emphasis is error in patient differences, error in the population average and error and calibration of the two arm estimates. Show gains from predicting patient differences relative to a common effect, as well as the spread of the estimated differences under a null or constant effect. Report assignment and mechanism breakdowns. There are six patient groups. Treating all of these cases as independent would substantially overstate precision.

### Interpretation

This is a test of transport to new cancers in a familiar simulation and writing environment. Neither language shift between actual hospitals nor the magnitude of unrecorded confounding is measured here. The original hybrid reader includes numerical parsing and its [known decimal limitation](pfn_estimator_decimal_2026-12-19.md). Keeping its original estimates gives a comparison with what the model would have done at the time of the original lock. The learned model does not parse clinical findings or require a dictionary of measurements.
