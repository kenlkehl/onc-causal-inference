# A learned reader for treatment studies

This research bundle turns dated notes into patient features without a clinical variable list. The shared network reads the text in each note. A second network learns which measurements in the current study's vocabulary are likely to carry additional information. Those features enter the same [treatment estimator](../study_effects/README.md) used by the hybrid reader.

## Try it

From the root of the research checkout, use the project Python environment. The [file format](../../scripts/estimator_lab/README.md) supports notes, optional structured variables and time series. The command writes to a new file. CPU-only execution works. For a long study, `--device cuda` can speed up reading the histories.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=artifacts/learned_history_example
python -m scripts.estimator_lab.example "$run"
python -m scripts.estimator_lab.predict research_models/learned_history \
    "$run/context.jsonl" "$run/query.jsonl" "$run/predictions.json" --endpoint binary
python -m scripts.estimator_lab.example "$run" --check "$run/predictions.json"
~~~

This example checks the interface. It is an artificial language with one simple task. See the [Python guide](../../docs/pfn_estimator_learned_inference_2026-12-19.md) for predictions with continuous outcomes, RMST, or multiple batches of new patients.

## What has been learned?

- [Sequence model](../../docs/pfn_estimator_within_study_2026-12-19.md) trained with differences between patients randomized to the same arm. It observes one response per person in each auxiliary trial.
- [Shared measurements](../../docs/pfn_estimator_correlated_2026-12-19.md) learned from associations across a different set of trials. The projection has 64 directions. They have no assigned clinical meanings.
- [Local measurements](../../docs/pfn_estimator_additional_2026-12-19.md) learned from the distribution of anonymous text units and their usefulness for predicting outcomes in other studies. The patient histories supplied as context determine the vocabulary and its local representation, up to another 64 coordinates.
- [Treatment model](../../docs/pfn_estimator_training_2026-12-18.md) trained on synthetic studies. In a new study it estimates the two arm means using the supplied observed treatments and outcomes. It has no access to the new patient's treatment or outcome.

The model manifest has SHA-256 `0e6df58eedc4e9ae72459f8945466d3f94b308990a03326c5d85a49a4eb43fdf`. This is the primary learned reader in the [new patient comparison](../../docs/pfn_estimator_new_patients_2026-12-19.md). The files contain fitted parameters, a tokenizer and aggregate statistics on synthetic notes. Loading checks the digests for all six artifacts. Use a trusted copy of the bundle.

## Interpretation

The reader is a research candidate. It can learn vocabulary specific to a synthetic chart writer and miss meaningful changes over time. The measurements in the notes may be insufficient for adjustment or detection of treatment interactions. Good calibration of observed outcomes alone cannot settle that question. The model has no real-patient validation and supplies no clinical recommendation.
