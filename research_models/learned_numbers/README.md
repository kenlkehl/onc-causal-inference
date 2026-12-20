# A numeric reader for free-text histories

This optional research model adds **80 measurements learned from the numbers, surrounding text and dates in a patient's notes**. It accompanies the [large text model](../learned_history_large/README.md). No list of labs, units or prognostic factors is required. An additional [series reader](../learned_series/README.md) can supply measurements from a structured source.

## What the files contain

* `pooling.pt` contains the trained chunk pooling, number attention, projection and temporal layers.
* `axes.npz` maps their 128 coordinates into a basis of 80. Its training used a separate panel of simulated randomized responses.
* `model.json` records the configuration, vocabulary, weight digests and four files required from the matched TinyOncBERT checkpoint. The SHA-256 of this manifest is `1df5f91e8fc220f16223813d09a653d49159fac9a4616a64a8a5e44af3526995`.

Use a trusted copy of the original six-layer TinyOncBERT. The large backbone is stored outside Git. The numeric reader uses the frozen language encoder and masked mention vectors from the multimodal PFN. The separate treatment predictor combines regressions fitted on the supplied study. No simulation code or historical studies are required in the [offline archive](../../docs/pfn_numeric_archive_2026-12-20.md).

## From the research checkout

Prepare [one factual study and new patient rows](../../docs/pfn_numeric_inference_2026-12-19.md). The following command assumes that the local language checkpoint is in the repository's artifacts directory.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.estimator_lab.numeric_patient predict \
    research_models/learned_history_large research_models/learned_numbers \
    artifacts/tinyoncbert_6l_384d context.jsonl query.jsonl predictions.json \
    --endpoint binary
~~~

For studies including named series add `--series-model research_models/learned_series`. For a local GPU add `--device cuda`. The treatment estimator still needs CPU resources.

## Evidence and limitations

The [full-scale study](../../docs/pfn_numeric_scale_2026-12-19.md) used 84,945 synthetic histories across 21 auxiliary populations. It learned from many simulated treatment questions about the same people. The clinical information documented in these notes can be much more accessible than in ordinary charts. Numeric mentions include incidental numbers as well as actual measurements. This model can confuse them, miss unrecorded factors or transmit documentation habits into both risk and treatment estimates. No real-world validation has been established.
