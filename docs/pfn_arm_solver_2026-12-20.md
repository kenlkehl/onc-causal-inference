# Computing the treatment arm regressions on a GPU

December 20, 2026 · A numerical comparison for the subgroup experiments

**Finding.** In one large synthetic study, most of the compute time went into the repeated arm regressions. The [device implementation](../oci/representation_lab/tensor_arms.py) reproduced the recorded error metrics within $1.1\times10^{-14}$ on that example. Elapsed time was about a fifth of the original in the two profiled runs. Both measurements are from one busy machine. They provide an engineering check, with little evidence about typical speed on other hardware.

## What is being computed?

The [estimator](../oci/estimator_lab/adaptive.py) fits several regressions and combines the forecasts. Some regressions use a shared coefficient across the two treatments. Others allow treatment-specific slopes. They compare correlated alternatives for many possible predictors and average over them, updating one part of the fit at a time. The repeated operations are largely weighted sums over the same patients and columns.

For example, let $X$ be the covariate library and $W$ the two columns of working regression weights. Each patient contributes only to the assigned arm. Let $X_0$ center each predictor separately within the two arms according to $W$. For a partial residual $r$, let $\bar r$ denote its weighted arm average copied back to the patients in that arm. Each update uses the two matrices

$$
I=(X_0\odot X_0)^T W,
\qquad S=X_0^T\operatorname{diag}(r-\bar r)W.
$$

The tensor code holds the matrices and the updated partial fits on the device. It uses the same working response, prior, shrinkage, order and counts of updates as [the original](../oci/estimator_lab/joint.py). This implementation uses double precision to isolate the change of device. The two sets of regression weights involve the same participants, with one active column per row. Nothing in this calculation requires the true effect or a counterfactual outcome.

## Timing

The example comes from the first randomized binary zero-effect design in the [uncommon benefit study](pfn_uncommon_benefit_2026-12-20.md), with 16,384 context patients, 1,024 queries and a rotation of 78 measurements. We timed one call to the full set of treatment predictions after setup. The GPU subgroup search was active for both. The machine has a Xeon Gold 6244 and two RTX A6000 GPUs. This run used one GPU.

| Measurement | Array arm regressions | Tensor arm regressions |
|---|---:|---:|
| Wall time for the prediction call | 94.3 s | 19.2 s |
| Process CPU time for the call | 41.7 s | 8.9 s |
| Process CPU time within the 13 arm regressions | 33.1 s | 1.4 s |
| Process CPU time in candidate searches | 4.3 s | 3.9 s |
| Process CPU time in the separate subgroup search | 1.2 s | 0.7 s |

Peak GPU memory allocated in the tensor process was about 284 MiB. The CPU times are cumulative process times, so nested procedures can overlap. They do not measure the GPU's own duration. The clock times include contention from other experiments. The measurements exclude encoding the patient histories, which were already available.

## Safeguards

The [regression tests](../tests/test_tensor_arms.py) compare the covariance update and fitted outcomes with the existing implementation using continuous, binary, constant and small studies, duplicated predictors and multiple regularization settings. Running on both CPU and GPU gave 43 passing cases. [Additional tests](../tests/test_device_subgroups.py) check that the execution scope restores the standard estimator and rejects mismatched feature sets.

The [comparison driver](../scripts/estimator_lab/device_subgroups.py) runs in a dedicated interpreter. It temporarily redirects the two imported regression functions only for that worker and restores them on exit. It refuses to run with other Python threads active. Keep this research utility out of multi-threaded services. The regular prediction interface retains its original implementation.

The driver checks the original panel specification and saves a second fingerprint for the tensor implementation, solver version and precision. All conditions in the device panel start from their original patient inputs. The software writes fresh results even when the original scores are available. It checks the study and feature fingerprints before comparing their aggregate errors. The eight completed original cases remain available separately. No cases from the two implementations are pooled.

~~~bash
for panel in vectors clinical; do
  d="lab/reader_work/group_$panel"
  original=$(python -m scripts.estimator_lab.group_studies "$panel" "$d")
  compute=(python -m scripts.estimator_lab.device_subgroups "$panel" "$d" "$d/device" --original "$original")
  key=$("${compute[@]}")
  if [[ "$panel" == vectors ]]; then ids=({0..11}); else ids=({0..5}); fi
  "${compute[@]}" --frozen "$key" --indices "${ids[@]}"
  "${compute[@]}" --frozen "$key" --report "$d/summary"
done
~~~

To compare with previously completed reference runs, invoke the same driver with the frozen identifier and the check flag. The diagnostic reports changes across all stored scalar error measures. It does not assert bitwise identity of individual patient predictions.

Across all eight matching original designs, the study inputs and outcome draws agreed exactly. The two sample sizes, two representations and six methods give 192 sets of error metrics. The largest absolute difference across all metrics was $1.54\times10^{-13}$ and the largest difference in mean squared CATE error was $6.77\times10^{-16}$. These checks cover binary zero-effect cases with both randomized and selected treatment. The ordered GPU passes for the other conditions are part of the larger study. The comparison against original forecasts is limited to these eight cases.

The full device run covered 936 oncology conditions and 1,872 vector conditions, with both 4,096 and 16,384 patients for the vector study. All passed support checks. The [results](pfn_uncommon_benefit_2026-12-20.md) compare the subgroup treatment models on these fitted studies. They do not extend the numerical agreement check beyond the eight matched controls.
