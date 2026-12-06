# Pre-registration: sealed evaluation of the causal foundation models

This document pre-registers the sealed evaluation described in
[PFN evaluation](../pfn_evaluation.md) and the
[held-out benchmark specification](heldout_benchmark_spec.md). It has two parts.

* **Part A, model fixes and retraining**, is fixed in this version, before any
  `heldout_bench` validation or test cohort exists.
* **Part B, tiers, methods, and endpoints**, is added after the validation tier
  is generated and scored and before the test arms are generated. It records the
  arm manifests, the methods and their checkpoint SHA-256s, the baseline-settings
  hash, the primary and secondary endpoints, the rules for collapsed and failed
  cohorts, and the bootstrap settings.

The SHA-256 of this file at each commit is logged with the sealed runs
(`benchmarks/sealed_ledger.jsonl`), and `unseal` requires the same
pre-registration hash for run 1 and run 2. Changes after a part is fixed go in
the deviation log at the end, with the date and the reason.

## Part A: model fixes and retraining

### A1. Run kinds

| Run kind | Models | Code |
|---|---|---|
| `run1` | The current checkpoints, unchanged: PFN v5 s45k, Option B v8 s1300, frozen-head s100, co-adapt s1200 | Legacy numerics (format 1). The sealed harness refuses a format 2 model in `run1` |
| `run2` | PFN `v5_fixed` (A3) and co-adapt `coadapt_fixed` (A4), plus a re-prediction of every `run1` model | Format 2 for the retrained models |

Both runs score the same classical baselines with the same frozen settings.
Re-predicting the `run1` checkpoints in `run2` checks that the legacy code paths
and the baselines are unchanged. The foundation-model adapters run PyTorch's
deterministic algorithms with a fixed cuBLAS workspace, so identical prediction
hashes are expected on the same GPU type and software. A different GPU or
library version can change low-order bits; any difference is reported, not
hidden.

### A2. Fixes to `SparseTabularCausalPFN`

Each fix sits behind a `TabularModelConfig` field. The field's default keeps the
legacy behaviour, so a format 1 checkpoint (saved without the field) loads with
the default and predicts exactly as before.
`tests/fixtures/tabular_pfn_legacy_golden.pt` holds outputs recorded with the
code before the fixes. `tests/test_tabular_pfn_fixes.py` requires the default
settings to reproduce them bit for bit. A checkpoint trained with any fix on is
saved as format 2.

**F1. Exact leave-one-out ridge residuals** (`loo_mode="exact"`,
`loo_max_leverage=0.98`).

The ARD LOO-CV ridges choose among penalties by a softmax over their
leave-one-out losses. The ridges are the propensity, outcome, R-learner
propensity, and effect ridges in `_fit_ard_loo_cv_ridge`. The legacy code
computes the hat-matrix diagonal in the primal form and clamps `1 - h` at a
floor. When there are at least as many columns as rows (D ≥ N), the hat
diagonal approaches 1, so the clamp turns the residuals into in-sample
residuals. That makes the smallest penalties look best.

The fix:

* **D ≥ N:** the exact dual form, in fp64. Let `Ã = A P^{-1/2}`, where `P` is
  the diagonal penalty with the intercept penalty on the first column. Then
  `e_i = [(ÃÃᵀ + I)⁻¹ y]_i / [(ÃÃᵀ + I)⁻¹]_ii`.
* **D < N:** the primal hat diagonal in fp64, with no clamp.
* **Masking:** a penalty whose largest leverage exceeds `loo_max_leverage` is
  dropped from the softmax. If every penalty exceeds it, none is dropped; the
  residuals are exact either way.

The test suite compares the residuals with brute-force refits that each leave
one row out.

**F2. No squared channel on binary columns** (`zero_x2_binary=True`).

The solver basis includes a squared, standardized channel (X²) for each column.
For a column with two distinct values, X² is an affine function of X, so the
channel duplicates the column and inflates its weight in the screening and
ridge bases. The fix zeroes X² on every column with at most two distinct finite
context values. The mask is computed from context rows only, at conditioning
time. It is stored on the conditioned memory and applied to query rows from
there.

No other change to the tabular model is part of the retrain.

### A3. Retrain `v5_fixed`

The recipe is the preset `v5_fixed` in `oci/tabular_pfn/presets.py`, run by
`scripts/run_tabular_pfn_v5_fixed_h200.sh`. It equals `v5_s45k_legacy` except
for F1 and F2. The saved model, prior, and training settings of
`artifacts/tabular_causal_pfn_v5_h200/checkpoint.pt` equal `v5_s45k_legacy`,
and a test checks the preset against the original launcher's flags.

| Setting | Value |
|---|---|
| Preset SHA-256 (`v5_fixed`) | `08feb3b4836d333feada93bdba1ea3b3e84b4ae788d389cb44bb950ee5b77f7c` |
| Preset SHA-256 (`v5_s45k_legacy`) | `10354b35bafc3f16cb5629044229c20863b633e28b517f1ec372450ff6b5bc63` |
| Steps, seed | 45,000 optimizer steps, seed 42 |
| Training episodes | The same seeds as v5. The prior code is unchanged in behaviour since v5 was trained (docstring edits only), so the episode stream is the same |
| Model to evaluate | The last checkpoint (`checkpoint.pt` at step 45,000). There is no checkpoint selection; `best_checkpoint.pt` is a training monitor and is not evaluated |
| Initialization | From scratch, with the same seed as v5 (no warm start) |
| Provenance | `RUN_DIR/train_args.json` records the resolved preset, any flag that differs from it (none expected), the SHA-256 of the `oci/tabular_pfn` sources, and the git commit. The launcher refuses uncommitted changes in `oci/tabular_pfn` and prints the final checkpoint's SHA-256 |
| Resume | Rerunning the launcher resumes. Resume refuses a different preset or training setting |

In-training monitoring evaluates prior-generated studies with the tier
registry's `selection` seeds (`benchmarks/pfn_tiers.json`). It never reads
`heldout_bench` data. The monitor does not choose the model to evaluate.

Legacy v5 checkpoint for `run1`: `artifacts/tabular_causal_pfn_v5_h200/checkpoint.pt`,
SHA-256 `22bb76ce2dfd21c6b8ca4916565bc9cda6adeb3801cc67be28644e2cce59de91`.
Its weights equal those of `best_checkpoint.pt` (also step 45,000).

### A4. Retrain `coadapt_fixed` (Stage-3 co-adaptation)

This section was amended on 2026-12-04, before `coadapt_fixed` training and
before any validation or test cohort existed (deviation log). The recipe is the
preset `coadapt_fixed` in `oci/longitudinal/option_b_presets.py`, run by
`scripts/train_coadapt_fixed_h200.sh`. Training starts after `v5_fixed`
finishes and after the `heldout_bench` validation arm is generated and
finalized.

* **Head fixes (F1, F2 in the hybrid head).** Option B's hybrid head has its
  own copy of the tabular solver (`_condition_and_query_hybrid` in
  `oci/longitudinal/option_b.py`). It takes both fixes from the head's
  configuration, so a format 2 head turns them on:
  * every `_fit_ard_loo_cv_ridge` call passes the head's leave-one-out mode;
  * the X² mask is computed on the raw context columns, explicit and learned,
    exactly as the tabular head computes it, and applied on the context and
    query sides.

  `tests/test_option_b_fixes.py` checks that the copy equals
  `SparseTabularCausalPFN` on the concatenated columns. The check covers the v4
  and v5 solvers, the legacy and the fixed settings, and inputs with binary and
  two-valued columns. Legacy checkpoints give unchanged predictions.
* **F3, Stream-A unmeasured confounder signs** (`--v23-unmeasured-conf-sign`:
  `same` (legacy) | `independent`).

  `_add_unmeasured_confounder` in `oci/longitudinal/mmai_v23.py` adds the
  optional confounder, in at most 20% of episodes. The fixed setting draws each
  sign from a dedicated stream seeded by `[episode seed, 0x5151]`, consumes the
  episode's own random stream exactly as before, and so leaves every other part
  of the episode unchanged. The setting applies to training and selection
  episodes.
* **Recipe.** The preset `coadapt_s1200_legacy` reproduces the co-adapt run
  (`artifacts/multimodal_causal_pfn_coadapt`). Tests check it against the
  launcher's command and the checkpoint's saved settings. The legacy recipe:
  * two-phase co-adaptation: head frozen for 250 steps, then tabular learning
    rate 2e-5 with L2-SP anchor 2e-4, and `--detach-head-on-notes-only`;
  * 1,500 steps at seed 42;
  * Stream-A episodes from `artifacts/mmai_v23_option_b_v8_cache`.

  `coadapt_fixed` differs from it in exactly four settings:

  | Setting | `coadapt_s1200_legacy` | `coadapt_fixed` |
  |---|---|---|
  | `tabular_init_dir` | `artifacts/tabular_causal_pfn_v5_h200` | `artifacts/tabular_causal_pfn_v5_fixed_h200` |
  | `tabular_init_checkpoint` | `best` (step 45,000) | `final` (`checkpoint.pt`, step 45,000) |
  | `v23_unmeasured_conf_sign` | `same` | `independent` |
  | `selection_heldout_root` | none | `artifacts/heldout_v1` (16 cohorts per generator) |

  The flags added in commit 704e742 (`--freeze-cate-gates`,
  `--screen-learned-during-warmup-only`) stay off; they were derived from a
  development cohort.
* **Checkpoint selection.** Every 100 steps, the selection CATE RMSE is the
  equal-weight mean of three parts, and `best_checkpoint.pt` (the evaluated
  model) is the step with the lowest value:
  * Nemotron `held_out_selection` designs with the registry's `selection` seeds;
  * Stream-A validation-split episodes with the registry's `selection` seeds;
  * a `heldout_bench` validation subset (`oci/longitudinal/heldout_selection.py`).
    It holds 16 cohorts per generator, 4 at each of the context sizes 100,
    200, 400, and 800; the 2,000- and 5,000-patient cohorts are not used. Within each
    (generator, size) cell, cohorts are ranked by the SHA-256 of
    `oci_stage3_checkpoint_selection_v1:` and the cohort ID. The subset's
    cohort IDs and input and oracle hashes are recorded in the checkpoint
    settings.

  Validation-tier results for `coadapt_fixed` are reported both on all
  validation cohorts and on the cohorts outside the selection subset.
* **Retired.** Option B v8 and frozen-head are not retrained. They appear in
  `run1` and, as re-predictions, in `run2` only.

## Deviation log

| Date | Deviation | Reason and safeguards |
|---|---|---|
| 2026-12-03 | Part A and the F1/F2 code changes were fixed before Part B, and the `v5_fixed` retrain starts before sealed run 1. The plan had the fixes after run 1 | At the user's request, to overlap the ~54 h retrain with validation and test generation. When the fix list and recipe were fixed, no validation or test cohort existed, so neither could have informed them. The legacy defaults reproduce the pre-fix outputs bit for bit (golden-fixture test), and `run1` refuses format 2 models |
| 2026-12-03 | The training monitor's episode seeds come from the tier registry (`selection`), not v5's `seed + 500_001` | This removes the overlap between monitoring and final-evaluation seeds. The monitor neither changes training nor chooses the evaluated checkpoint |
| 2026-12-04 | Part A4 was amended with the implemented fixes, the `coadapt_fixed` preset, and the selection-subset rule (it had said it would be, before training). A1 now states that the foundation-model adapters run deterministic GPU kernels | No validation or test cohort existed when A4 was fixed. Repeat runs of the adapters on the pilot gave identical prediction digests under deterministic kernels; the pilot predictions were not scored |
| 2026-12-05 | The `v5_fixed` run was stopped twice by the shell's terminal job control (after steps 2,675 and 4,595) and resumed from `checkpoint.pt` at steps 2,000 and 4,000. A resume reseeds the context-size draws from the resume step, so later episodes differ from an uninterrupted run's | The process was stopped by a signal (state `T`), not by an error in the code; the relaunch runs detached from the terminal. Resume refuses a different preset or training setting, and the episode seeds are unchanged |
| 2026-12-05 | At the investigator's request, the `heldout_bench` context pool grew from 800 to 5,000 patients, with context sizes 2,000 and 5,000 added to 100–800, in all arms. The validation arm was regenerated (the 1,100 patients per corpus already rendered are reused from the request cache) before `coadapt_fixed` training and before the specification was frozen. A4's selection subset keeps its four sizes | 800 context patients is small for many realistic effect structures. No test cohort exists. The earlier validation export and its results (validation runs `v1` and `v2`, and the baseline tuning) are kept but superseded; the baseline tuning is rerun with the same pre-declared grid on the regenerated arm |
| 2026-12-05 | Correction to the 2026-12-05 row on the `v5_fixed` restarts: the stops were host-memory exhaustion, not terminal job control. A third stop came after step 6,587. Each time the Slurm job reached its 100 GiB memory limit; the job recorded five out-of-memory kills, and the first stopped run had 11 of its 12 data workers. With a worker killed, the main process waited indefinitely | The job's memory counters and per-process memory logs showed the training's main process growing by about 95 MB per step while the workers stayed flat. A probe on the training host (PyTorch 2.15, cuDNN 9.26, H200) ran the training step on production-sized episodes: host memory grew 12.9 MB per episode as trained, 12.9 with the legacy numerics, 11.8 without gradient checkpointing, and 0.18 with PyTorch's cuDNN attention backend off |
| 2026-12-05 | Training (tabular and Stage 3) turns off PyTorch's cuDNN scaled-dot-product-attention backend (`disable_cudnn_attention` in `oci/tabular_pfn/training.py`). `v5_fixed` resumes from its step-6,000 checkpoint with it; steps after 6,000 from the stopped segments, which never reached a checkpoint, are discarded. A resume keeps the run's original `train_args.json`; the fix commit is recorded here and in the watchdog log | An engineering change only: the model, recipe, prior, and episode seeds are unchanged, and the flash and memory-efficient backends compute the same attention up to bf16 rounding (resumed runs are not bitwise reproducible in any case). `coadapt_fixed` has not started and trains with the same setting. Any further restart is logged here |
