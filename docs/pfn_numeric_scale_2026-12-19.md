# Does the numeric pathway improve with more historical examples?

December 19, 2026 · Matched full-scale study of the PFN text encoder

The [development comparison](pfn_numeric_transfer_2026-12-19.md) used a smaller historical sample for the PFN reader than for the largest convolutional reader. Increasing the historical sample previously helped the convolution. This experiment uses all 84,945 historical records in the 21 auxiliary populations for a matched comparison of numeric inputs. The scaling, training and epoch-selection partitions remain disjoint. The limited historical sample was nested in these populations. All comparisons use the unsealed synthetic training corpus.

## What changes

Use identical note chunks and identical contextual embeddings at numeric mentions. In the first fit supply the actual number to the PFN's attention layer. In the second fit set just this input to zero. Raw prose and mention positions are still available to the second fit. Use the same seed, architecture, optimization settings and 96 training tasks in both fits. Keep the epoch with the lowest historical held-patient loss for each reader. Orient the 128 hidden features with the independent historical panel, aiming for 80 coordinates at penalty .15 as in the [matched development comparison](pfn_numeric_transfer_2026-12-19.md). If either produces fewer directions, choose a lower common penalty based on training counts alone and document it. No patient outcome used to evaluate a treatment study enters the encoder training or projection.

The downstream treatment estimator stays frozen. Compare four uses of these data.

1. Replace the 80 shared convolutional coordinates with the PFN's 80. Keep the same 64 local features.
2. Append the PFN to the original 144 text features. This tests whether it adds useful information or makes estimation harder.
3. Repeat the second experiment in the presence of a separately encoded 64-dimensional record of numeric measurements. This distinguishes a useful extraction from information already available in the other modality.
4. Compare both PFN variants in each setting. Within a setting they have the same number of columns and see the same histories and trial responses in training.

Use the six development study populations to inform the prospective choice of a text and a combined reader. Keep the [reserved cohort study](pfn_reserved_histories_2026-12-19.md) separate. Compare both individual and average treatment-effect errors, arm prediction errors and grouped calibration before interpreting the magnitude of a gain in heterogeneity. Check which simulated mechanisms benefit and the error under constant effects.

## Reproduction

Create the [chunk files](../scripts/estimator_lab/pfn_values.py) for all auxiliary histories. Use one consistent version of the encoder and tokenizer for every shard, including the independent prediction populations. The memory-mapped loader checks the saved arrays and avoids making a second full-sized copy. It requires storage for the uncompressed arrays. A full fit accesses randomly ordered patients across the population.

~~~bash
cache=/path/to/numeric_cache
w=lab/reader_work
out="$w/whole"
for kind in pfn masked; do
  python -m scripts.estimator_lab.pfn_learn "$cache" "$out/$kind" "$kind" --stride 1 --mapped --bf16
  python -m scripts.estimator_lab.pfn_read "$cache" "$out/$kind" {0..5} --stride 1 --mapped --penalty .15
  python -m scripts.estimator_lab.pfn_read "$cache" "$out/$kind" {0..2} --stride 1 --mapped --penalty .15 --group extra
done
panel=(python -m scripts.estimator_lab.reader_panel "$out/dev" {0..5})
views=(view_large+view_{pfn,masked} view_large+view_{pfn,masked}+view_series view_{pfn,masked}+view_local)
paths=(--paths "$w/recorded/develop" "$out"/{pfn,masked}/values/develop)
"${panel[@]}" "${paths[@]}" --views "${views[@]}" --probes
"${panel[@]}" "${paths[@]}" --views "${views[@]}"
"${panel[@]}" --views "${views[@]}" --report "$out/summary"
~~~

See [offline prediction](pfn_numeric_inference_2026-12-19.md) for a separate interface that requires the trained reader and its matched historical projection.
