# Continuous outcomes in the oncology PFNs

For a treatment comparison at a fixed follow-up time, the target is the difference between two conditional mean outcomes. For example, suppose symptom burden is scored from zero to 100 and lower is better. Means of 32 on treatment and 40 on the comparator give an estimated effect of −8 points for patients with this profile. Neither arm mean is a forecast of the exact score one patient will have.

The tabular and multimodal presets train one network per input modality across binary, continuous and [restricted mean survival time](rmst_training_and_validation.md) studies. In a continuous study, the context provides treatment assignments and numerical outcomes. The model uses the context to estimate the outcome location and scale. It returns arm means and a contrast in the original outcome units. Higher scores may be favorable or adverse. Define the sign before interpreting a difference as benefit.

## What the validation experiments measure

Both experiments use synthetic outcomes. Each draw saves the two conditional means and their difference in the oracle. These are defined before sampling observation noise. The available records may omit information the simulator uses, so the full-state effect can be more specific than any effect recoverable from the recorded history.

* **Tabular** draws use assigned Round 1 validation programs. They retain the baseline covariates, missingness and assignment mechanism. A [separate response generator](../causal_programs/continuous.py) transforms the program's underlying risks into control means and applies one of five contrasts. These cover zero, a constant nonzero difference, a smooth function of the source risk difference, a threshold and an interaction. Changing other query patients leaves an individual’s two means unchanged. The oracle stores the planned contrast in `requested_effect` and its realized class in `effect`. For example, a source risk difference of zero throughout a study yields a zero contrast.
* **Multimodal** draws reuse the finalized baseline records and query membership of an unsealed pilot or validation export. They use the [benchmark's own treatment and outcome functions](../heldout_bench/mechanisms.py), including nonlinear modifiers and a set of secondary challenges. Relabeling uses no language model. The default [design](../benchmarks/continuous_validation.json) includes prestructured columns and supplies no role hints.

Both experiments cross Gaussian, standardized Student t with four degrees of freedom and centered, scaled lognormal noise with three variance laws. Conditional standard deviation is constant, varies with baseline prognosis, or varies with both prognosis and treatment. All three noise distributions have conditional mean zero. The full tabular schedule has three draws per noise and variance combination. Correlated queries and contexts from one underlying program travel together in the benchmark bootstrap.

## Generate and score

Use fresh output directories. Tabular generation requires an assigned validation round and the rounds environment, including `OCI_HELDOUT_ORACLE_ROOT`. The assignment ledger stays unchanged.

```bash
python -m oci.evaluation.continuous_validation generate-tabular \
  --round-number 1 --output-root artifacts/round_01_validation_structural_20261216/continuous
python -m oci.evaluation.continuous_validation score --references-only \
  --source tabular --input-root artifacts/round_01_validation_structural_20261216/continuous \
  --output-root artifacts/round_01_validation_structural_20261216/scores/continuous
```

The following commands require the completed validation manifest and its matching patient worlds.

```bash
python -m heldout_bench.continuous \
  --source-root artifacts/heldout_2026-12-09 \
  --output-root artifacts/heldout_continuous --jobs 3 --resume
python -m oci.evaluation.continuous_validation score --references-only \
  --source multimodal --input-root artifacts/heldout_continuous \
  --output-root artifacts/continuous_multimodal_references --jobs 3 --resume \
  --feature-cache artifacts/validation_reference_features
```

Rerun either command with `--resume` after an interruption. Label generation rechecks the source manifest, patient worlds, design and code, then verifies the files in each completed corpus. It repeats unfinished corpora without contacting a writer. Keep the hidden `.relabel-validation` directory beside the exported arm. Scoring checks its input and method settings, code and bootstrap size before reusing predictions. Choose a fresh destination when those inputs change.

`--jobs` controls the number of simultaneous label workers or CPU reference fits. Workers can each hold a large patient table in memory. Reduce this value if memory is tight and limit BLAS and OpenMP to one thread per worker. PFN methods run one at a time.

For the adjusted reference methods, both endpoint commands can use the same optional `--feature-cache` directory on a fast disk. It stores per-patient word and phrase counts, numeric observations and structured summaries from unsealed synthetic inputs. Each cohort selects its terms and numeric keys, fits TF-IDF, reduces the text dimensions and fits the tabular transformations using the context patients. The cache reuses fitted features only for identical records, structured inputs and ordered context and query IDs. Treatments and outcomes are read separately for each study. The PFNs read their original inputs. A cache can be rebuilt from the source exports.

The [tabular](../benchmarks/continuous_tabular_methods.json) and [multimodal](../benchmarks/continuous_multimodal_methods.json) configurations include arm means, ridge regressions and gradient-boosted trees per arm, and a ridge R-learner. **The prespecified primary comparator is boosting.** Read its error alongside the ridge R-learner and predicting zero effect. The latter two scored better overall on visible Round 1 validation. Improvement over boosting alone would leave open whether the model improved on either of them. The R-learner estimates treatment propensity and mean outcome out of fold, then fits the effect on the residuals. It clips propensities to [0.05, 0.95]. The adjusted methods fit features on context patients and clip standardized values and missingness flags to [−10, 10]. The ridge penalties range from 0.1 to 100,000. Once the specified checkpoints are available, omit `--references-only` and choose new output directories.

The runner saves and verifies a digest of all predictions before opening the oracle. It checks model weights, encoders and baseline specifications on resume, including dependencies within a method. The command and `by_noise.json` list boosting, ridge R and zero effect first. The `comparisons` section of `diagnostics.json` reports mean paired differences in normalized treatment-effect RMSE against each, with cluster bootstrap intervals when there are enough independent patient worlds. Negative values favor the model being evaluated. `cohorts.jsonl` records scores and descriptors. The diagnostics weight each cohort equally. The oracle constant in the detailed scores uses hidden truth and is only a diagnostic.

## Round 1 tabular references

Nine programs with 1–11 observed columns give 27 draws with nine context sizes each, ranging from 50 to 20,000 patients. The following results cover the reference methods only. Each draw uses the same 200 query patients across sizes. Six draws have constant effects, including three exact zeros. The table summarizes the 243 cohorts. The normalized error for one cohort is the root mean squared difference between predicted and true effects, divided by the standard deviation of observed outcomes in that draw's entire context pool. The same denominator applies to all nine sizes. In record-based validation, `outcome_scale` also uses the observed reference pool. The separate `population_outcome_sd` is the expected factual outcome standard deviation across patients, treatments and outcome noise, accounting for both treatment propensities and arm-specific variances.

| Predictor | Mean normalized error | Mean error on heterogeneous draws | Mean within-cohort correlation | Median calibration slope | Spurious spread |
|---|---:|---:|---:|---:|---:|
| Zero effect | 0.301 | 0.312 | 0.000 | — | 0.000 |
| Arm means | 0.600 | 0.612 | 0.000 | — | 0.000 |
| Ridge per arm | 0.475 | 0.499 | 0.190 | 0.238 | 0.368 |
| Ridge R-learner | 0.305 | 0.343 | 0.318 | 0.762 | 0.124 |
| Boosting per arm | 0.471 | 0.468 | 0.416 | 0.247 | 0.449 |

Correlation uses heterogeneous draws and scores a constant prediction as zero. The calibration slope comes from regressing true effects on predictions with an intercept within a cohort, restricted to cohorts where both vary. Spurious spread is the average standard deviation of predictions on constant-effect draws, in units of the reference-pool standard deviation.

The R-learner has lower average error and a calibration slope closer to one than boosting. Boosting recovers more of the patient ordering. Its slope near 0.25 indicates predictions that vary much more than justified by the corresponding variation in true effects. On this set, a zero prediction has lower average error even among the heterogeneous draws. Breaking the results down by context size changes that picture.

| Context size | Ridge R-learner error | Boosting error | Predicting zero | Median boosting slope |
|---:|---:|---:|---:|---:|
| 50 | 0.541 | 0.845 | 0.301 | 0.075 |
| 800 | 0.247 | 0.435 | 0.301 | 0.321 |
| 2,000 | 0.275 | 0.338 | 0.301 | 0.334 |
| 5,000 | 0.211 | 0.269 | 0.301 | 0.530 |
| 20,000 | 0.217 | 0.180 | 0.301 | 0.749 |

The ridge R-learner first beats zero at 800 context patients and boosting first does so at 5,000. All errors in the table use the reference-pool outcome scale. The zero scores stay constant because each draw reuses the query patients and reference scale. The comparisons describe these specific simulations and context sizes. They provide a check on the trained PFNs and do not establish accuracy in clinical data.
