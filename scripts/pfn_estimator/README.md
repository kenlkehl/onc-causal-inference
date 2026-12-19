# Comparing estimators on the tabular causal PFN

These utilities reproduce the [matched estimator comparison](../../docs/pfn_estimator_comparison_design_2026-12-18.md). The model variants live only in these research scripts. Only load trusted checkpoints. A `research.pt` file stores weights with its model and comparison configuration. Use `run.model_for` for inference with those weights. The stock PFN loader cannot reconstruct the experimental readout or interaction gate by itself.

The [results report](../../docs/pfn_estimator_comparison_2026-12-18.md) links the full score archive and mathematical analyses.

## Reproduce a run

Run from the repository root on Linux with the repo dependencies installed. The reported run used Python 3.13.7, NumPy 2.3.5, SciPy 1.15.3, torch 2.13.0, pandas 3.0.5 and two 48 GB RTX A6000 GPUs. Set the following variables in each terminal. Put the outputs on one local filesystem that supports advisory file locks. Start with an empty output directory for a new experiment.

```bash
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PARENT=artifacts/SparseTabularCausalPFN_round01_unified_v4/checkpoint.pt
OUT=/tmp/oci-estimator-comparison
mkdir -p "$OUT"
```

Use the trusted step 5,500 file with its optimizer state. Its expected SHA-256 is recorded in [calibrate.py](calibrate.py). The calibration samples two disjoint halves of the same 144-study panel. Both must complete before adaptation. The calibrated loss weights are set once.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.pfn_estimator.calibrate "$PARENT" "$OUT/calibration0.jsonl" 0
CUDA_VISIBLE_DEVICES=1 python -m scripts.pfn_estimator.calibrate "$PARENT" "$OUT/calibration1.jsonl" 1
```

Run one worker per available GPU in separate terminals, setting `CUDA_VISIBLE_DEVICES` accordingly. A single worker can also complete the whole comparison. The job order can differ across machines. Each of the 27 fits uses one GPU. Calibration and adaptation both use BF16 attention. Test predictions use FP32 attention.

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.pfn_estimator.compare "$PARENT" "$OUT"
```

If interrupted, run the worker again with the same directory, code and arguments. It can recover from a completed eight-step block and from complete lines of a partial evaluation. Check that the logs contain no remaining failure. The terminal output records the sequence and variant claimed. Each directory contains `run.log` and `evaluate.log` when launched by a worker. A completed evaluation has `research.pt` and `evaluation.jsonl`. The original training checkpoint is read only.

## Verify and analyze

```bash
python -m scripts.pfn_estimator.analyze "$OUT" "$OUT/analysis" --verify-weights
```

For the results archive use the directory containing `calibration0.jsonl` and the three numbered subdirectories as `$OUT`. Omit `--verify-weights` when weights are absent. The tool checks all saved designs, ordered training draws, common input fingerprints, endpoint-specific oracle moments, and the error decomposition. A change to the generator, array serialization or numerics of data generation may change digests. Accelerator kernels can change floating-point predictions between runs with the same data.

The 5,000 paired resamples preserve all cases drawn from one population. They condition on the realized networks. Negative error differences favor the first method. Positive gain differences favor the first method. Missing ratios are undefined, for example when true within-study variation is zero.

| File | Contents |
|---|---|
| `runs.csv` | Weight hashes, training counts, gradient clipping and readout accuracy |
| `summary.csv`, `sequence.csv` | Pooled and separate estimates for each sequence and breakdown |
| `paired.csv` | Paired contrasts, population bootstrap intervals and each sequence's difference |
| `populations.csv` | Study-weighted summaries for individual incomplete-record populations |
| `exact.csv` | Change in estimated effects under exact reversals of treatment assignment |
| `scale.csv` | Supplemental test of calibration transfer from the earlier development populations |

In the tables, `cate` is the root mean squared error of the conditional treatment effect, `average` is the error of the predicted mean effect on the query patients, and `within` measures error after centering within study. `zero` assigns everyone zero effect and `flat` assigns everyone that model's mean effect. `gain` divides the reduction in squared error over `flat` by the true within-study variance and expresses it as a percentage. `amplitude` projects centered predictions on centered truth. `slope` reverses this regression. Binary and normalized RMST errors have been multiplied by 100. Continuous errors are divided by the study's noise scale.

For `scale.csv`, each network and endpoint gets a centered calibration slope learned exclusively on the old incomplete-record development panel. Restrict the slope to [0,1] and leave the new cohort's predicted mean unchanged. This tests whether shrinking predictions toward their own mean can rescue differentiation. The optimistic gain is a separate ceiling for one nonnegative linear multiplier chosen with all fresh truth in hand, pooled across sequences. It can permit scaling beyond the outcome bounds and has no prospective interpretation.

## Additional evidence with larger randomized cohorts

The [nested experiment](../../docs/pfn_estimator_context_design_2026-12-18.md) uses the same weights at both sample sizes. A single process prepares the plan. Its manifest has SHA-256 `78eca990086b07ed104500385cbcfd567abc4f772f7e2cd5085e3f98f04464a1`. Use one or more GPU workers for the scoring stage, as for the primary comparison. Run the summary once all workers have finished.

```bash
python -m scripts.pfn_estimator.nested "$OUT" plan
CUDA_VISIBLE_DEVICES=0 python -m scripts.pfn_estimator.nested "$OUT" score
python -m scripts.pfn_estimator.nested "$OUT" summary
python -m scripts.pfn_estimator.figure "$OUT/analysis" "$OUT/paired.png"
```

The figure command requires matplotlib. The `nested_paired.csv` file includes both the change from increasing the context size for one estimator and the change in the difference between two estimators. A positive `larger-smaller` difference in gain means personalization improved as the cohort grew. The equivalent sign for RMSE is negative.

## Additional checks

The [assignment study](../../docs/pfn_assignment_check_design_2026-12-18.md) holds the baseline weights fixed. A supplemental repeat uses the weights with all three changes. It compares an added product identified solely from treatment assignment against the unmodified and shuffled inputs. The optional mechanism trace measures the selection stages using the simulated column identities only after the regression fit. The final supplemental script uses the earlier pilot's archived weights to give context on the same new populations. That comparison uses the first sequence only.

```bash
python -m scripts.pfn_estimator.assignment "$OUT" scan
python -m scripts.pfn_estimator.assignment "$OUT" score
python -m scripts.pfn_estimator.assignment "$OUT" summary
python -m scripts.pfn_estimator.assignment "$OUT" score --variant all
python -m scripts.pfn_estimator.assignment "$OUT" summary --variant all
python -m scripts.pfn_estimator.mechanism "$OUT"
python -m scripts.pfn_estimator.mechanism "$OUT" --summary
PRIOR=artifacts/SparseTabularCausalPFN_v5_mechanism_pilot_2026-12-18
python -m scripts.pfn_estimator.reference "$OUT" "$PARENT" "$PRIOR" start v4 gate mean both summary
```

The structural assignment study and the previous-pilot comparison both have separate output directories. The per-model trace writes `mechanism.jsonl` in the corresponding fit folder. No training resume command, promotion decision, benchmark seal or production configuration depends on these scripts.

## Exploratory search before the adjustment regressions

This check was specified after seeing the failure on structural controls. It investigates whether a second route for pair features helps beyond a binary assignment-only scan. It reuses the 1,008 fresh incomplete-record, clean control and structural cases that were already scored. Hold all fitted parameters fixed for each of the three unmodified v5 fits and each of the three fits with all changes. This is a diagnostic on previously observed mechanisms.

1. Split each feature into two groups at a context-only threshold as close as possible to the median without splitting ties. For an even split, place the threshold midway between adjacent observed values. Preserve missing values. In each pair compute contrasts among patients with both variables observed. No marginal association test is needed to propose a pair.
2. For treatment assignment, apply the binary factorial contrast and simultaneous bound in the [assignment protocol](../../docs/pfn_assignment_check_design_2026-12-18.md). Retain the strongest qualifying pair.
3. For prognosis, separately within each treatment arm estimate the same four-cell contrast with the outcome as response. Require at least 16 patients per cell in each arm. Use the larger of a cell-variance and a pooled arm-variance estimate for its sampling variance. Use the arm-specific Kaplan–Meier working time for RMST and truncate continuous responses at ±5 context SD from the mean. Combine the two contrasts by inverse variance weighting. This can pick up treatment effects confined to one arm. It measures association with outcomes and cannot identify the causal role of a pair. Retain the strongest standardized contrast above $\sqrt{2\log(2M/0.01)}$, with $M$ the full number of feature pairs. This threshold is a heuristic for the outcome search.
4. Append the agreement indicator for each distinct discovery, up to two columns. Use the same thresholds for query patients. Recompute the complete prediction, including all learned screens. Repeat with those columns shuffled using identical permutations within context and within query as a negative control. If there is no discovery the unchanged prediction applies in both conditions.

Analyze the assignment-only and combined screens separately. Report treatment-effect and arm errors including false heterogeneity on nulls. A strong result on the designed controls can identify a mechanism. It cannot establish a safe rule for routine use. A fair future training experiment would need to confront selection on the same context, continuous nonlinearities, missingness, treatment-only predictors, correlated proxies and more than two interacting variables.


```bash
python -m scripts.pfn_estimator.prescreen "$OUT" plan
python -m scripts.pfn_estimator.prescreen "$OUT" score
python -m scripts.pfn_estimator.prescreen "$OUT" summary
```

The geometric comparison with equally weighted ridge on all products is reproducible using `python -m scripts.pfn_estimator.dense_pairs "$OUT/dense_pairs.csv"`. It uses the binary design matrix alone and addresses the accuracy limit on independent query patients for a pure interaction.

## Standalone estimators

The [classical comparison](../../docs/pfn_estimator_classical_design_2026-12-18.md) and [per-study MLP](../../docs/pfn_estimator_mlp_design_2026-12-18.md) use the exact checks, fresh populations, structural controls and nested randomized cohorts. The neural R-learner fits two networks from scratch per study with separate folds for nuisance fitting, residuals and stopping. This code uses scikit-learn 1.6.1. Running parts of a given command in parallel is optional. The outputs contain the digests of the scripts used to score them, so retain the same checkout when verifying the files.

```bash
for i in 0 1 2 3 4
do
    python -u -m scripts.pfn_estimator.classical "$OUT" "$i"
done
for i in 0 1 2 3
do
    python -u -m scripts.pfn_estimator.mlp "$OUT" "$i"
done
python -m scripts.pfn_estimator.mask_bound "$OUT" "$OUT/analysis"
python -m scripts.pfn_estimator.standalone_report "$OUT" "$OUT/analysis" --traces
```

The last command reads all three sequences of the original, Bayesian and combined variants. Run the mechanism study before using `--traces`. The report pairs every case with each method by covariate, outcome, treatment and oracle fingerprint. It also checks whether any elastic net fits emitted warnings. Arm predictions marked `raw` include the PFN's fitted feature gates, ridge penalties and endpoint bounds. They are internal diagnostics. The independent comparators have no pretrained weights.

## Explicit interaction models

All of these simulations run on CPU. Each compares predictions with the known population effect in its own family. Read the [statistical assumptions and results](../../docs/pfn_soft_pair_theory_2026-12-18.md) before interpreting the reported error rates. The first three scripts accept `--start` and `--stop` for disjoint block ranges. The summaries below read either the reported split files or the equivalent single file per experiment. Mixing both layouts in the same directory would duplicate simulations.

```bash
mkdir -p "$OUT/theory"
for name in soft_pairs joint_pairs multiple_pairs
do
    python -u -m "scripts.pfn_estimator.$name" "$OUT/theory"
    python -m "scripts.pfn_estimator.$name" "$OUT/theory" --summary
done
python -m scripts.pfn_estimator.side_information "$OUT"
python -m scripts.pfn_estimator.side_information "$OUT" --summary
python -m scripts.pfn_estimator.bound_figure "$OUT/theory/brackets.csv" "$OUT/bounds.png"
```

## Comparing study size, width and the prediction limit

The [finite-sample calculations](../../docs/pfn_r_learner_theory_2026-12-18.md) give population bounds with known nuisance functions. The MLP and exact posterior use all 96 simulated blocks. The PFN comparison uses a paired subset with 32 blocks and contexts of 2,048 or 5,000. The CPU scores are prerequisites for this GPU check. Multiple GPU workers can share the output directory as in the main comparison.

```bash
for i in 0 1 2 3
do
    python -u -m scripts.pfn_estimator.oracle_mlp "$OUT" "$i"
done
python -m scripts.pfn_estimator.oracle_mlp "$OUT" --summary
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.pfn_estimator.oracle_pfn "$OUT" score
python -m scripts.pfn_estimator.oracle_pfn "$OUT" summary
```

`oracle_mlp/oracle_summary.csv` reports each size and effect magnitude and the risk under the specified mixture. `analysis/oracle_pair_summary.csv` uses identical blocks for all models. The column `raw` in these two files denotes the per-study MLP with all input columns. The `compact` and `append` comparators have privileged feature information. `known_size` and `shrink` know the true effect magnitude. `bayes` always denotes the exact posterior in the oracle tables. `pfn_bayes` is the trained network with an approximate Bayesian pair gate.

## Per-study optimizer sensitivity

This follow-up uses fresh binary populations to distinguish optimization failures from weak information. Complete both development parts and freeze the selected learning rates before the replication fits. Each command reads and writes the `optimization` folder in the comparison output.

```bash
for i in 0 1
do
    python -u -m scripts.pfn_estimator.mlp_optimization "$OUT" "$i" --stage develop
done
python -m scripts.pfn_estimator.mlp_optimization "$OUT" --stage tune
for i in 0 1
do
    python -u -m scripts.pfn_estimator.mlp_optimization "$OUT" "$i" --stage replicate
done
python -m scripts.pfn_estimator.mlp_optimization "$OUT" --stage summary
```

## Transfer the tuned input scaling rule

Complete the optimizer selection, standalone studies and oracle comparisons above first. The rate for the scaled MLP was fixed at 0.03 on the development populations. The two final commands below replace the earlier summaries with the full set of comparisons, including this additional standalone method.

```bash
for i in 0 1 2
do
    python -u -m scripts.pfn_estimator.scaled_transfer "$OUT" "$i"
    python -u -m scripts.pfn_estimator.scaled_transfer "$OUT" "$i" --oracle
done
python -m scripts.pfn_estimator.standalone_report "$OUT" "$OUT/analysis" --source full --traces
python -m scripts.pfn_estimator.oracle_pfn "$OUT" summary --scaled
```

The main comparison plot uses all three training sequences and requires Matplotlib. It can be generated from the results archive alone.

```bash
python -m scripts.pfn_estimator.figure "$OUT/analysis" "$OUT/estimator-comparison.png"
```

## Does hidden dropout matter?

After the optimizer replication, repeat it with all hidden activations retained. Each layer still draws the same random mask during training for reproducible minibatch order. The forward pass discards the mask. All prediction calls check that dropout is in evaluation mode.

```bash
for i in 0 1 2
do
    python -u -m scripts.pfn_estimator.dropout_check "$OUT" "$i"
done
python -m scripts.pfn_estimator.dropout_check "$OUT" --summary
```

The paired errors and bootstrap intervals are in `optimization/dropout.csv`.

## Replay the training trajectory

After completing the oracle MLP study, recover training loss, validation loss and query errors at the original checkpoints for the 20,000-patient case with a strong hidden interaction. Each replay checks the final predictions' error and stopping epochs against the original experiment.

```bash
for i in 0 1 2 3
do
    python -u -m scripts.pfn_estimator.mlp_path "$OUT" "$i"
done
python -m scripts.pfn_estimator.mlp_path "$OUT" --summary
```

In `oracle_mlp/trajectory.csv`, training and validation loss use the observed ±1 outcome. A predictor of zero has loss 1. The conditional effect RMSE is in risk percentage points. The slope is the uncentered projection of the prediction onto the true effect, with 1 indicating correct signal amplitude. Predictions can vary for reasons unrelated to the signal.

## Compare arm-specific evidence in an explicit learner

Run after scoring all standalone classical comparators. This [diagnostic](../../docs/pfn_estimator_classical_design_2026-12-18.md#why-did-the-standalone-method-lose-on-a-genuine-product) reproduces the 12 original control studies and tests the weighting rule on 48 additional populations. Its four rules change only the evidence weights given to pair candidates. It assumes complete binary inputs with adequate sample sizes in each of the four cells within each arm.

```bash
for i in 0 1 2 3
do
    python -u -m scripts.pfn_estimator.arm_evidence "$OUT" "$i"
done
python -m scripts.pfn_estimator.arm_evidence "$OUT" --summary
```

The paired results in `arm_evidence/comparison.csv` are in risk percentage points. In the treatment-effect scenarios, `true_pair_mass` denotes a normalized working evidence weight and `top` counts studies where the true pair has the best score among pairs. The privileged rule (`oracle_rmse`) gives all weight to the correct pair. The three non-original methods remain experimental.

Score the three frozen PFN designs on the arm replication populations after the CPU arm study finishes. The first command can use separate GPU workers in the same way as the main comparison.

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.pfn_estimator.arm_pfn "$OUT" score
python -m scripts.pfn_estimator.arm_pfn "$OUT" summary
```

The paired results are in `arm_evidence/matched.csv`. For the symmetric interaction, `vs_treated` compares RMSE with the same true effect carried in the treated arm alone. Positive values indicate higher error on the symmetric studies.

## Diagnose the incomplete-record binary results

Run after the classical scores. See the [design of the paired comparisons](../../docs/pfn_estimator_classical_design_2026-12-18.md#why-were-patient-differences-hard-to-predict-on-the-varied-binary-studies). The diagnostic verifies the original observations, risks and treatment effects against each existing score.

```bash
for i in 0 1 2 3
do
    python -u -m scripts.pfn_estimator.binary_diagnosis "$OUT" "$i"
done
python -m scripts.pfn_estimator.binary_diagnosis "$OUT" --summary
```

In `binary_diagnosis/comparison.csv` the `vs_original` bounds compare each method with the original explicit method in the same setting. The `vs_random`, `vs_full` and `vs_eight` bounds use that original method in the corresponding reference setting. All are differences in within-study gain, in percentage points. The results using knowledge of variable identity or missing values are privileged diagnostics.

## Test the representation of one clinical trait

The [matched rotation study](../../docs/pfn_representation_design_2026-12-18.md) compares identical patient data in two orthogonal coordinate systems. The first part fits explicit methods to all contexts. The second injects the same inputs at the actual integration point for the 32 learned features and scores the baseline tabular weights. No language model, clinical notes or trained multimodal encoder is used in this diagnostic. The GPU command uses locks to permit multiple workers.

```bash
for i in 0 1 2 3
do
    python -u -m scripts.pfn_estimator.representation "$OUT" "$i"
done
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.pfn_estimator.representation_pfn "$OUT"
python -m scripts.pfn_estimator.representation "$OUT" --summary --pfn
```

Read `representation/comparison.csv` for treatment-effect error before and after rotation. `rotation_rms` measures the RMS change in the prediction for the same patient.
