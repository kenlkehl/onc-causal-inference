# Learned text reader with 80 shared directions

The [study](../../docs/pfn_estimator_parallel_2026-12-19.md) uses two sets of auxiliary experiments on the same synthetic patients to identify variation that repeats across trials. A neural network learns how to predict those features from the text and timing of the notes. The directions are unnamed. The reader also fits up to 64 local features on the current study's pretreatment text. The larger reader and the [compact reader](../learned_history/README.md) share a vocabulary, local feature model and treatment estimator. See the [comparison in new cohorts](../../docs/pfn_estimator_transport_2026-12-19.md) for evaluation design.

For a local example with this model, run the following commands in the research checkout with the project environment.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=artifacts/learned_large_example
python -m scripts.estimator_lab.example "$run"
python -m scripts.estimator_lab.predict research_models/learned_history_large \
    "$run/context.jsonl" "$run/query.jsonl" "$run/predictions.json" --endpoint binary
python -m scripts.estimator_lab.example "$run" --check "$run/predictions.json"
~~~

The [Python interface](../../docs/pfn_estimator_learned_inference_2026-12-19.md) takes this folder in place of the compact reader directory. It can also use the [numeric reader](../learned_series/README.md). The [standalone archive](../../docs/pfn_estimator_portable_2026-12-19.md) can include this variant.

~~~bash
mkdir -p artifacts/learned_study
python -m scripts.estimator_lab.portable artifacts/learned_study/large.zip --history research_models/learned_history_large
~~~

Manifest SHA-256 `e1239a94320b12ca3fd355283995d3b5d68a2918228122a38071e2d52912e2ca`. Only load trusted artifacts. The checkpoint contains learned weights, a tokenizer and aggregate statistics. The reader was trained entirely on synthetic data. The clinical relevance of the measurements, validity of adjustment and calibration of predictions have yet to be demonstrated in real populations.

The [numeric note reader](../learned_numbers/README.md) reads amounts within free text. This differs from the series reader, which expects dated structured values. Use either or both with this history model. An [extended export](../../docs/pfn_numeric_archive_2026-12-20.md) can also package the language weights required for number attention.
