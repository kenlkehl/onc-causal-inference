# Numerical precision in the tabular PFN

The model has separate choices for ridge regression and study attention.
Both are part of the saved model configuration. Loading or resuming a
checkpoint uses its own settings. A checkpoint created before these options
existed uses `original` ridge and `auto` attention. These are also the defaults
for existing presets. The weights, optimizer and outcome targets have the
same shapes under all these settings.

| Option | Choices | Scope |
| --- | --- | --- |
| `--ridge-precision` | `original`, `mixed` | Cross-validated ridge fits in the tabular head, including the head used by the multimodal model |
| `--attention-precision` | `auto`, `fp32`, `fp32_eval` | Tabular study layers, both context and query attention, including streamed prediction |

Choose the attention policy to match the use of the model.

| Policy | Training | Evaluation and prediction |
| --- | --- | --- |
| `auto` | BF16 on supported CUDA devices | Same as training |
| `fp32_eval` | BF16 on supported CUDA devices | FP32 |
| `fp32` | FP32 | FP32 |

The BF16 path uses autocast for the tabular study layers. Devices without
BF16 support use FP32. For `fp32_eval`, both `model.eval()` and PyTorch
inference mode select FP32. The evaluation and prediction commands set
evaluation mode. In Python, call `model.eval()` before scoring. Calling
`torch.no_grad()` alone leaves a model in its current phase.

During multimodal training, the parent model sets the arithmetic for the
whole forward pass. A frozen tabular head stays in evaluation mode with its
weights fixed. Gradients can still pass through it to the temporal encoder.
With `fp32_eval`, the study layers use BF16 on supported GPUs throughout
training, including the initial freeze and notes-only microsteps. Calling
`eval()` on the parent switches every path to FP32 study attention.

The explicit FP32 path partitions large context and query workspaces across
independent patients or feature slots. Every sample attention calculation
still sees all context patients. In the last layer each query mixes all
slots, then only the outcome token needs cross-attention. For large contexts,
the model also shares the context projections across treatment and
propensity queries when they fit together. During training it recomputes
one block of projections at a time in the backward pass. Otherwise two
copies of all projected keys and values can exceed a GPU’s memory even
for a small batch of queries. The text and longitudinal encoders keep
their own precision settings.

## Use the settings

For mixed ridge, BF16 training attention and FP32 evaluation and prediction,
use a fresh directory. On one GPU replace the torchrun prefix with `python -m`.

```bash
torchrun --standalone --nproc-per-node=8 -m oci.tabular_pfn.cli train \
  --run-dir artifacts/mixed-study --preset SparseTabularCausalPFN \
  --device cuda --ridge-precision mixed --attention-precision fp32_eval
```

To continue an existing exact-LOO run under different arithmetic, use a
trusted, stationary recovery snapshot. It must include `train_args.json`,
`checkpoint.pt` and `metrics.jsonl` ending at the same completed step.
Include the best checkpoint when one exists. Its step must be positive
and no later than the recovery step. The copier checks the recorded
schedule, including context sizes and optimizer settings, and the prior
library hash. Older checkpoints can store that hash in `settings`.

```bash
python -m scripts.fork_tabular_precision --source "$SNAPSHOT" --out "$NEW_RUN" \
  --ridge-precision mixed --attention-precision fp32_eval
torchrun --standalone --nproc-per-node=8 -m oci.tabular_pfn.cli resume \
  --run-dir "$NEW_RUN" --preset SparseTabularCausalPFN --device cuda
```

Supply the same preset, schedule and any run overrides used originally.
The copy records source file hashes, the last completed step, the previous
settings and the new settings in `precision_changes`. It preserves the original
study sequence, metrics, weights and AdamW moments. The historical best
checkpoint retains its original arithmetic. Subsequent optimization can
follow a different numerical trajectory. Disclose the transition in any
training comparison.

Both tabular and multimodal `predict` accept the options. Omitting them
replays the checkpoint settings. An explicit override warns about changed
predictions. Score both treatment means and their difference on representative
data before changing inference settings. For RMST, multiply an error in
fractions of the horizon by the horizon in days. For continuous outcomes
the model computes the mean and SD on the centered histogram grid first.
Adding the baseline only once limits rounding error for outcomes with
little variation around a large absolute level.

## How the mixed solver works

The `mixed` setting requires `--loo-mode exact`. The penalty grid, intercept
penalty, leave-one-patient-out deletion, leverage cutoff and blending rule
are shared with the original exact solver. The arithmetic can affect both
gradients and predictions. The word *exact* describes the analytic deletion
formula. It does not promise bitwise agreement across arithmetic modes.

* For a tall design, the solver forms the Gram matrix and right-hand side
  in blocks of 1,024 rows using IEEE FP32 products and FP64 accumulation.
  A single batched FP64 Cholesky factor underlies the query solve and
  leave-one-out fit. The solver projects row blocks using a small inverse
  triangular factor. Backward recomputes each tile to bound saved memory.
* A failed factorization or extreme scale triggers a full double solve.
  Large variance inflation triggers a rebuild of both sufficient statistics.
  The solver recomputes leverage in double for penalties close to interpolation
  or a selection boundary. If the design required a rebuild, the solver
  checks the spread of the cross-validation errors on the retained grid.
  A flat curve triggers a double-precision leverage calculation for the
  remaining approximate fits on that grid. A nonfinite leverage projection
  triggers a new double solve, including its gradient path.
  Nonfinite inputs and failures of the double solve propagate as errors.
* When features outnumber patients, or counts are equal, the dual solve
  forms the patient Gram matrix once in double precision. A rank-one update
  handles the intercept, including unequal weights in patient resamples.
  This gives the residual and the diagonal of the residual operator directly.
  A separate query solve uses FP32 when its pivots and scale permit it.
* A relaxed matrix multiplication policy, including TF32, disables the
  optimized FP32 path. The solver does not change global matmul settings.
  Risk-set sums and survival working times retain their double precision.

## Verify on the intended device

Use a trusted mixed-endpoint checkpoint and an unused output path. The
benchmark draws synthetic studies. It compares the two solvers at a fixed
attention setting, with warmup and alternating measurement order. It also
reports the difference from the original checkpoint’s inference settings
when attention changes. These are two different comparisons. Select
`--attention-precision fp32_eval` to test both paths in one invocation.
The JSON field `mode_dtypes` records the attention precision per mode.

```bash
OCI_RIDGE_STRESS=cuda python -m pytest -q tests/test_tabular_mixed_ridge.py
python -m scripts.benchmark_tabular_ridge --checkpoint "$CHECKPOINT" \
  --sizes 400 1200 4000 20000 --p 500 --attention-precision fp32 \
  --kinds binary continuous rmst --out "$RESULTS"
```

The training timing covers the forward and backward passes of `condition()`.
The reported fractions for ridge and attention count only forward events.
Activation recomputation contributes to the elapsed backward time.
The query loss supplies the backward gradients. Its own calculation, data
generation, optimizer update and multi-GPU synchronization are outside the
timed region. `peak_GiB` measures allocated GPU memory in those timed
regions. `including_query_peak_GiB` also captures the intervening query
and loss calculation. A separate end-to-end training comparison is
needed to estimate elapsed time and cost. The model and solver both participate in the sealed
method hash. Freeze the implementation before opening an evaluation.
