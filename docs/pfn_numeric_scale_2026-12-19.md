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

## How much information survived?

The full fit used 72,203 patients for estimating weights, 8,494 for selecting the epoch and 4,248 for scaling. The smaller fit used 18,160, 2,155 and 1,081 respectively from the same 21 cohorts across five cancers. The smaller fit already had access to 96 historical supervision targets defined using the larger training panel. More records also mean more optimizer steps at the same number of epochs. These comparisons measure the benefit of this entire training change.

Both readers selected the last of 24 epochs at both scales. With exact amounts the held-patient loss was −.384 for the smaller fit and −.507 for the larger fit. With the amount input disabled these values were −.251 and −.386. Lower is better on this historical task. These numbers are on different validation samples across scales. The next comparison uses **the same people** throughout.

The table gives mean diagnostic R² in 512 additional people from each of six development cancers. The diagnostic has the considerable advantage of knowing which measurements are relevant and how to combine them. It learns to recover each measurement with a ridge fit on the representation of 4,096 patients, then applies the known function. The columns correspond to interactions of weight change and call frequency, creatinine and performance status, a cancer-specific factor on its own, and a three-way combination of a cancer finding, frequency of visits and hemoglobin. The outcome estimator is never given these labels.

| Features | Timing | Labs | Cancer finding | Three factors |
|---|---:|---:|---:|---:|
| Large text reader | .625 | .849 | .639 | .601 |
| Add smaller PFN with amounts | .732 | .893 | .630 | .611 |
| Add full PFN with amounts hidden | .647 | .858 | .636 | .595 |
| Add full PFN with amounts | .810 | .907 | .633 | .621 |
| Large text reader and dated series | .778 | .869 | .631 | .595 |
| Add full PFN with amounts hidden | .798 | .879 | .626 | .600 |
| Add full PFN with amounts | .840 | .913 | .619 | .613 |
| Full PFN with amounts and local phrases alone | .798 | .895 | .429 | .593 |

The full numeric input improved timing recovery in all six cancers compared with its matched control. With text, adding the actual numbers to the PFN changed the recovery of **weight change** from .671 to .842. Call frequency was already measured well (.939 and .937). The large text reader was still useful for cancer-specific findings. In the three-factor case the difference in recovery between the two full PFN versions was .026. When limited to one learned coordinate per factor this difference was only .001 (.337 to .338). Retaining information in a large vector and making its important interactions easy to find are separate objectives.

## Did it improve treatment estimates?

**The best use of the PFN was to add its measurements to the text reader.** The PFN with local phrases and no shared convolutional features gave less accurate estimates. Training with more historical examples gave the largest improvements on arm predictions. For binary treatment effects alone the smaller fit was slightly better.

These are errors on the same six cancers, with five treatment mechanisms and 30 conditions per endpoint. Lower is better except in the last column. CATE and ATE errors measure the estimated patient differences and their average, respectively. Arm error includes both predicted means. The two calibration columns measure the gap between group averages of the predicted and true means within an arm, grouping by predicted value. All errors are root mean squares. Binary errors are in percentage points, continuous errors in units of the simulation's noise scale, and RMST errors in percent of the horizon. The final column shows the percentage reduction in squared error for **differences between patients** compared with predicting the same effect for everyone, after removing each mean.

| Endpoint | Reader | CATE | ATE | Arm error | Calibration 0 | Calibration 1 | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Text | 7.00 | 2.00 | 10.22 | 2.30 | 2.15 | 27.0% |
|  | Add smaller PFN | 6.78 | 2.00 | 9.82 | 2.21 | 2.04 | 32.0% |
|  | Add full PFN with amounts hidden | 7.03 | 2.03 | 10.31 | 2.21 | 2.09 | 26.6% |
|  | Add full PFN | 6.81 | 2.02 | 9.45 | 2.26 | 1.97 | 31.4% |
|  | Text and dated series | 6.74 | 2.01 | 9.57 | 2.24 | 2.07 | 32.8% |
|  | Add PFN with amounts hidden | 6.71 | 2.02 | 9.58 | 2.23 | 2.07 | 33.5% |
|  | All three | 6.64 | 2.00 | 9.43 | 2.18 | 1.97 | 35.0% |
|  | PFN and local phrases | 6.92 | 2.12 | 10.00 | 2.36 | 2.06 | 29.6% |
| Continuous | Text | .228 | .063 | .464 | .082 | .079 | 44.6% |
|  | Add smaller PFN | .223 | .060 | .443 | .085 | .078 | 46.8% |
|  | Add full PFN with amounts hidden | .226 | .061 | .462 | .079 | .075 | 45.1% |
|  | Add full PFN | .217 | .057 | .422 | .074 | .072 | 49.3% |
|  | Text and dated series | .222 | .063 | .425 | .079 | .071 | 47.7% |
|  | Add PFN with amounts hidden | .219 | .060 | .424 | .075 | .068 | 48.7% |
|  | All three | .216 | .055 | .418 | .074 | .070 | 49.5% |
|  | PFN and local phrases | .228 | .059 | .457 | .081 | .068 | 44.1% |
| RMST | Text | 7.56 | 1.64 | 9.09 | 2.35 | 2.36 | 46.0% |
|  | Add smaller PFN | 7.32 | 1.65 | 8.74 | 2.32 | 2.33 | 49.5% |
|  | Add full PFN with amounts hidden | 7.55 | 1.63 | 9.13 | 2.36 | 2.35 | 46.1% |
|  | Add full PFN | 7.28 | 1.59 | 8.41 | 2.27 | 2.31 | 50.0% |
|  | Text and dated series | 7.30 | 1.70 | 8.49 | 2.36 | 2.39 | 50.0% |
|  | Add PFN with amounts hidden | 7.28 | 1.69 | 8.50 | 2.37 | 2.34 | 50.2% |
|  | All three | 7.19 | 1.63 | 8.36 | 2.30 | 2.34 | 51.3% |
|  | PFN and local phrases | 7.61 | 1.64 | 8.98 | 2.35 | 2.27 | 45.1% |

For text alone, the full numeric addition lowered CATE error in 16 of 18 comparisons by cancer and outcome. With a separate series it helped in 17 of 18. Each pooled gain held when leaving out any one cancer. In binary studies the error in average effects stayed near two points. Giving the PFN the exact amount helped relative to hiding it, but the incremental benefit diminished in the presence of the series.

### Which differences did the model find?

The first row in each pair below uses the original large text reader. The second adds the full PFN. The entries measure the reduction in centered squared effect error. A negative value means that predicting a constant effect would have been more accurate after removing the study mean.

| Outcome | Text input | Weight and calls | Kidney function and performance | Cancer finding | Three factors |
|---|---|---:|---:|---:|---:|
| Binary | Original | 8.9% | 40.5% | 45.0% | −0.8% |
| | With numbers | 20.8% | 44.7% | 45.7% | −0.7% |
| Continuous | Original | 40.4% | 69.2% | 52.6% | 4.0% |
| | With numbers | 54.6% | 72.1% | 53.8% | 4.0% |
| RMST | Original | 44.1% | 69.7% | 54.3% | 7.1% |
| | With numbers | 60.0% | 69.2% | 54.2% | 6.7% |

The model learned the most from numbers in the timing comparison. With both the numeric and series readers the corresponding gains were 33.1%, 54.0% and 63.5%. The three-factor effect remained very difficult even though the diagnostic could recover much of it when given the identities of the factors. With zero true effect, adding the PFN to text changed the pooled within-study standard deviation of predicted individual benefit, from .33 to .40 points for binary, .0076 to .0055 for continuous and .25 to .43 points for RMST.

The repeated use of these six populations makes the results exploratory. The [prospective comparison](pfn_reserved_histories_2026-12-19.md) fixes the two readers that use amounts, tests the incremental benefit of the separate series, and includes matched controls for additional width. The [historical variable study](pfn_historical_variable_overlap_2026-12-20.md) asks how much benefit depends on having answered similar clinical questions in other populations.
