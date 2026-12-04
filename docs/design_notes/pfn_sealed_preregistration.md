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
and the baselines are unchanged. Identical prediction hashes are expected on
the same hardware. GPU kernels that are not deterministic (atomic `index_add_`
in the per-cohort k-means, bf16 attention) can produce small differences. Such
differences are reported, not hidden.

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

These changes are planned and not yet implemented. Their code, the
`oci/longitudinal/option_b_presets.py` entry, and the resolved recipe are added
to this section before `coadapt_fixed` training starts and before the test arms
are generated. The deviation log records the amendment.

* **Head fixes:** F1 and F2 in Option B's hybrid head, which has its own copy of
  the tabular solver. The copy calls `_fit_ard_loo_cv_ridge` and builds the X²
  channel in `oci/longitudinal/option_b.py`. A v5 equivalence test runs the
  copy with binary columns under the legacy and the fixed settings.
* **F3, Stream-A unmeasured confounder signs** (`unmeasured_conf_sign`:
  `"same"` (legacy) | `"independent"`).

  The Stream-A episode generator in `oci/longitudinal/mmai_v23.py` adds an
  unmeasured confounder with the same sign to treatment and outcome, so the
  confounding bias always has one sign. The fixed setting draws each sign
  independently from a dedicated random stream, so legacy episodes stay
  unchanged.
* **Recipe:** the co-adapt recipe of `scripts/train_multimodal_pfn_h200.sh`
  (`--tabular-freeze-steps 250 --detach-head-on-notes-only`, tabular learning
  rate 2e-5, anchor 2e-4), starting from the `v5_fixed` final checkpoint.
  The flags added in commit 704e742 (`--freeze-cate-gates`,
  `--screen-learned-during-warmup-only`) stay off; they were derived from a
  development cohort.
* **Checkpoint selection:** the dual evaluation uses only the registry's
  `selection` tier, as an equal-weight composite of three parts:
  * a `heldout_bench` validation subset of 16 cohorts per generator;
  * Nemotron `held_out_selection` designs;
  * Stream-A episodes with registry seeds.
* **Retired:** Option B v8 and frozen-head are not retrained; they appear in
  `run1` and as re-predictions in `run2` only.

## Deviation log

| Date | Deviation | Reason and safeguards |
|---|---|---|
| 2026-12-03 | Part A and the F1/F2 code changes were fixed before Part B, and the `v5_fixed` retrain starts before sealed run 1. The plan had the fixes after run 1 | At the user's request, to overlap the ~54 h retrain with validation and test generation. When the fix list and recipe were fixed, no validation or test cohort existed, so neither could have informed them. The legacy defaults reproduce the pre-fix outputs bit for bit (golden-fixture test), and `run1` refuses format 2 models |
| 2026-12-03 | The training monitor's episode seeds come from the tier registry (`selection`), not v5's `seed + 500_001` | This removes the overlap between monitoring and final-evaluation seeds. The monitor neither changes training nor chooses the evaluated checkpoint |
