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
| `--attention-precision` | `auto`, `fp32` | Tabular study layers, both context and query attention, including streamed prediction |

The `auto` policy uses BF16 autocast where supported on CUDA. The `fp32`
policy keeps the study layers in single precision and partitions large
workspaces across independent patients or feature slots. Every sample
attention calculation still sees all context patients. These options leave
the text and longitudinal encoders’ precision settings alone.

## Use the settings

For new training with the mixed solver and FP32 attention, use a fresh
directory. On one GPU replace the torchrun prefix with `python -m`.

```bash
torchrun --standalone --nproc-per-node=8 -m oci.tabular_pfn.cli train \
  --run-dir artifacts/fp32-study --preset SparseTabularCausalPFN \
  --device cuda --ridge-precision mixed --attention-precision fp32
```

To continue an existing exact-LOO run under different arithmetic, use a
trusted, stationary recovery snapshot. It must include `train_args.json`,
`checkpoint.pt` and `metrics.jsonl` ending at the same completed step.
Include the best checkpoint when one exists.

```bash
python -m scripts.fork_tabular_precision --source "$SNAPSHOT" --out "$NEW_RUN" \
  --ridge-precision mixed --attention-precision fp32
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
fractions of the horizon by the horizon in days.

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
  or a selection boundary, and for particularly flat, ill-conditioned fits.
  Nonfinite inputs and failures of the double solve propagate as errors.
* When features outnumber patients, or counts are equal, the dual solve
  forms the patient Gram matrix once in double precision. A rank-one update
  handles the intercept, including unequal weights in patient resamples.
  This gives the residual and the diagonal of the residual operator directly.
* A relaxed matrix multiplication policy, including TF32, disables the
  optimized FP32 path. The solver does not change global matmul settings.
  Risk-set sums and survival working times retain their double precision.

## Verify on the intended device

Use a trusted mixed-endpoint checkpoint and an unused output path. The
benchmark draws synthetic studies. It compares the two solvers at a fixed
attention setting, with warmup and alternating measurement order. It also
reports the difference from the original checkpoint’s inference settings
when attention changes. These are two different comparisons.

```bash
OCI_RIDGE_STRESS=cuda python -m pytest -q tests/test_tabular_mixed_ridge.py
python -m scripts.benchmark_tabular_ridge --checkpoint "$CHECKPOINT" \
  --sizes 400 1200 4000 20000 --p 500 --attention-precision fp32 \
  --kinds binary continuous rmst --out "$RESULTS"
```

The training timing covers the forward and backward passes of `condition()`.
The query loss supplies the backward gradients. Its own calculation, data
generation, optimizer update and multi-GPU synchronization are outside the
timed region. A separate end-to-end training comparison is needed to estimate
elapsed time and cost. The model and solver both participate in the sealed
method hash. Freeze the implementation before opening an evaluation.
