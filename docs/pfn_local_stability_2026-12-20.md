# What happens when the reader learns too much from a few records?

December 20, 2026 · Development study of numerical stability and prediction quality

In an 80-person fictional example, the average predicted difference in binary risk for five new patients was **1.92 percentage points** on the CPU and **8.96 points** on the GPU. The same patients, model files, program and settings were used on both devices. Six consecutive fits were compared on the GPU and four on the CPU. Exact repetition on the CPU reproduced the answer. Two GPU fits with deterministic algorithms also matched each other.

To identify the source, take the GPU inputs to the treatment estimator and replace one set of columns at a time with the CPU version. Swapping the shared language features moved the average to 8.96 points. Swapping the numeric attention features moved it to 9.16. The three measurement trajectories agreed on both devices. Swapping just the **study-specific language features** moved the average to 1.89 points. The final fitting algorithm in all of these comparisons ran on the CPU.

## Why the local language features are vulnerable

The model learns 64 new coordinates from how words and dates vary in the study. The [local projection](../oci/note_learning/study_space.py) whitens directions and rotates them towards non-Gaussian patterns. With so many directions for just 80 people, one way to create a non-Gaussian coordinate is to give one patient an extreme value. Patient order, the random starting basis for dimensionality reduction and numerical differences between processors can all change the result. Even when the subspaces agree, using different axes can change which interactions the subsequent sparse regression finds.

The two fits in this example agreed on essentially the same subspace. For each fit, **64 different people** accounted for the largest absolute value in each of its 64 local features. The median across features of the fraction of variation contributed by their most influential person was 76% on CPU and 78% on GPU. In the six development populations with 4,096 context patients the corresponding medians were only 0.4% to 0.7%.

For one coordinate, consider the $n$ people with values and write $S=\sum_i(x_i-\bar x)^2$. After deleting person $i$ and recentering, the sum becomes

$$
S_{-i}=S-\frac{n}{n-1}(x_i-\bar x)^2.
$$

This follows by substituting the new mean $(n\bar x-x_i)/(n-1)$. The quantity $1-S_{-i}/S$ measures the sensitivity to one patient. Another description is $1/\sum_i w_i^2$, where $w_i=(x_i-\bar x)^2/S$. It equals the number of contributors if the nonzero contributions are equal. Its median across the 64 features was around 1.7 in the example. This is a concentration diagnostic. The effective number of independent outcomes needed to measure an effect is a different question.

## Candidate changes

Only the 64 local text coordinates can change. Shared language and amount features, user-supplied structured data, vector streams and the measurement timeline stay in place.

* **Original** keeps the original fitted coordinates.
* **Guarded** removes a coordinate if deleting one person removes at least a quarter of its centered sum of squares. A constant or wholly missing coordinate is also removed. The choice of a quarter is a sensitivity rule. With 80 people, an indicator for three patients fails and an indicator for four passes.
* **Compact** first limits the number of fitted directions to the integer part of the square root of the number of available histories, up to the original limit. This keeps the number of degrees of freedom of an orthogonal rotation, $d(d-1)/2$, below half the number of histories. It then uses the same guard. The parameter count motivates a comparison rather than establishing a statistical cutoff.
* **Shared** discards the local coordinates for this comparison.

The [screen](../oci/representation_lab/local_support.py) sees context features alone. In the example, it dropped the entire local block on both processors. Replaying the two fits gave average predictions of −0.0945 and −0.0953 points. There is no known true effect for this example. Agreement supports the diagnosis of a stability problem. Accuracy needs its own comparison.

## Accuracy and device comparison

Use the same six development cancers and separate 512 prediction patients in each. Refit local features with the first 80, 256 and 1,024 patients from each 4,096-person study. The same vocabulary and raw measurement arrays are supplied to the CPU and GPU routines. This isolates the local projection. The two shared feature sets are the previously frozen 80 language and 80 numeric coordinates on these patients. The [scoring code](../scripts/estimator_lab/local_feature_support.py) uses the same arm solver for every configuration. It can reuse a fit only when its input values are identical.

Use the five earlier [development designs](../scripts/estimator_lab/clean_panel.py), then a sixth study per cancer with a treatment effect only in a small subgroup. A binary characteristic with minority prevalence 3.5–12% in the original study defines that subgroup. The group can influence treatment and prognosis. There is no label for it in the text estimator. Vary the sign of its effect across cancers. Keep study characteristics, assignment and observed outcomes paired across input choices. Exclude unsupported survival horizons and cases with fewer than five context patients in either treatment arm across all methods together.

The primary questions are how much the guard reduces differences between devices and what it costs in patient-level treatment effect error. Also examine errors in average effects, conditional means under both treatments and calibration, including performance among the uncommon patients. An approach can give identical device predictions by deleting a helpful feature. In this comparison the number of truly independent populations is six. Individual conditions and sample sizes reuse people.

## Reproduction

The [example generator](../scripts/estimator_lab/stability_example.py) reproduces the 85 fictional histories used for the hardware check. To compare devices, use a fresh directory and the [exported predictor](pfn_numeric_archive_2026-12-20.md) with its measurement tagger. Supply the matching backbone path if it is external.

~~~bash
python -m scripts.estimator_lab.stability_example /tmp/reader_example
cd /path/to/learned_study
d=/tmp/reader_example
for fit in original guarded compact shared
do
    for device in cpu cuda
    do
        python run_numbers.py "$d/context.jsonl" "$d/query.jsonl" "$d/${fit}_${device}.json" \
            --endpoint binary --device "$device" --time-features curves --local-fit "$fit"
    done
done
~~~

In a separate deterministic GPU run I checked that the 50–50 combination of the two model predictions matched the two standalone fits to within $10^{-11}$. The guard removed all 64 local features in this example. The absolute CPU–GPU gap in the average predicted effect fell to **0.00083 percentage points**. Fitting at most eight local features and applying the same guard kept five and gave a gap below 0.001 points. These comparisons say how much the answer varies. This example cannot establish accuracy.

Use the original cleaned notes, recorded development features, numeric reader outputs and large history model. Both CPU and GPU are required for the comparison. The device option specifies the common regression solver.

~~~bash
d=lab/reader_work/local_stability
run=(python -m scripts.estimator_lab.local_feature_support "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report
~~~
