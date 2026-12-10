# Pre-registration: sealed evaluation (`2026-12-09`)

This document pre-registers the single-run sealed evaluation (`sealed_2026-12-09`)
of `SparseTabularCausalPFN_2026-12-09` and `MultimodalTabularPFN_2026-12-09` on
`heldout_2026-12-09` ([benchmark specification](heldout_benchmark_spec_2026-12-09.md)).

* **Part A (model architecture, featurization, and training recipes)** is fixed
  here before any `heldout_2026-12-09` validation or test cohort is rendered and
  before `SparseTabularCausalPFN_2026-12-09` or `MultimodalTabularPFN_2026-12-09`
  begins training.
* **Part B (manifest hashes, checkpoint SHA-256s, and frozen baseline settings)**
  is recorded after training completes and the `validation` arm is scored, before
  any sealed test arm (`test_iid`, `test_shift`) is generated.

The SHA-256 of this file is recorded in `benchmarks/sealed_ledger.jsonl` and
verified by `python -m oci.evaluation.sealed unseal`. Any change after a part is
fixed is appended to the deviation log with date and rationale.

---

## Part A: Models, training recipes, and evaluation design

### A1. Single-run sealed protocol (`sealed_2026-12-09`)

`RUN_KINDS = ("sealed_2026-12-09",)` replaces the earlier two-run (`run1`/`run2`)
design. One sealed evaluation run scores:

1. **`SparseTabularCausalPFN_2026-12-09`** (`sparse_tabular_causal_pfn`, final
   checkpoint at step `45,000`) on `ExplicitMultimodalFeaturizer`
   (`multimodal_presence_2026-12-09`).
2. **`MultimodalTabularPFN_2026-12-09`** (`multimodal_tabular_pfn`, final
   checkpoint at step `1,500`) combining `ExplicitMultimodalFeaturizer`
   (`multimodal_presence_2026-12-09`) with the presence-aware 4-d cross-modal
   `StructuredTemporalEncoder`.
3. **Classical CATE baselines** on two label-free feature suites:
   * `baselines_explicit` (on `ExplicitMultimodalFeaturizer`, settings in
     `benchmarks/baseline_hparams_explicit.json`, tuned only on `validation`),
     whose **`causal_forest_explicit`** is the primary classical comparator;
   * `baselines` (on `TextStreamFeaturizer` `text_stream_v2`, settings in
     `benchmarks/baseline_hparams.json`, tuned only on `validation`).

No legacy checkpoints are scored in `sealed_2026-12-09`. Both foundation-model
adapters enforce deterministic PyTorch kernels and fixed cuBLAS workspace.

### A2. Explicit multimodal featurizer (`multimodal_presence_2026-12-09`)

Implemented in `oci/longitudinal/multimodal_pfn.py` (`ExplicitFeatureConfig`)
and `oci/longitudinal/events.py`, wired through `ExplicitMultimodalFeaturizer`
in `oci/evaluation/sealed_fm_methods.py`:

* **220-d structured summary** (`patient_summary_vector` + nadir/peak + ICD),
  automatically zero-filled with exact missingness handling when any stream is
  absent (e.g., `notes_only`, `longitudinal_no_pros`, `pros_only`).
* **64-d informative-presence & burstiness block** (`patient_presence_vector`):
  * 48-d within-stream stats across `labs`, `vitals`, `encounters`, `pros`
    (11-d per stream: counts, short/long windows, burst ratio, inter-event gap
    quantiles/CV, recency gap, dropout indicator + 4-d acute inpatient/ED
    streak/recency stats);
  * 16-d cross-modal stats (`cross_modal_presence_vector`: active-stream count,
    joint 7-d/14-d multi-stream burst density, cross-modal inter-event cadence,
    lab-without-PRO / note-without-lab asymmetries).
* **Always-on 26-d note timeline & cadence block**
  (`extract_note_timeline_and_cadence_features`: 16-d timeline + 10-d note
  cadence/burstiness/mention-density features, safely zeroed when `notes = []`).
* **Unsupervised text & numeric channels:** `SentKM-256` (balanced clauses),
  `[MASK]`-anchored `NumKM-128` (`tau = 0.70`), and context-only
  correlation-deduplicated 1–2gram clinical TF-IDF (`192` cols, `max_corr = 0.60`).

All channels degrade cleanly with zero crashes on any subset of modalities
(`notes_only`, `longitudinal`, `longitudinal_no_pros`, `pros_only`, `labs_only`).

### A3. Stage-2 Pure-Tabular PFN (`SparseTabularCausalPFN_2026-12-09`)

Recipe: `SparseTabularCausalPFN_2026-12-09` in `oci/tabular_pfn/presets.py`,
launched by `scripts/train_sparse_tabular_causal_pfn_2026-12-09.sh`.

| Setting | Value |
|---|---|
| Preset SHA-256 | `ae895e62640dcd019d6c67085dedbbe90a10b14860b40a356ea08e5356cd26c8` |
| Numerical fixes | Exact fp64 LOO ridge residuals (`loo_mode="exact"`, `loo_max_leverage=0.98`), zeroed squared channel on two-valued columns (`zero_x2_binary=True`) |
| Prior mixture (8 families) | `(0.14, 0.08, 0.14, 0.14, 0.12, 0.12, 0.12, 0.14)` adding 8th family `informative_presence_ehr` |
| `informative_presence_ehr` | 1–5 modality blocks (including single-block PRO-only tables), exhaustive MCAR + informative presence/burstiness/dropout + `Burden → Density ← Access` collider patterns, nonlinear shapes (`linear`, `quadratic`, `tanh`, `hinge`, `step`, `band`) and pairwise interactions/conjunctions in $T$, $Y_0$, and $\tau(x)$ |
| Steps, seed, context | `45,000` steps, seed `42`, `N_ctx ∈ [80, 8000]`, `P ∈ [20, 3500]`, `grad_accum_steps = 12`, `disable_cudnn_attention` |
| Evaluated checkpoint | **Final checkpoint** (`checkpoint.pt` at step `45,000`); zero checkpoint selection |

### A4. Stage-3 Multimodal PFN (`MultimodalTabularPFN_2026-12-09`)

Recipe: `MultimodalTabularPFN_2026-12-09` in
`oci/longitudinal/multimodal_pfn_presets.py`, launched by
`scripts/train_multimodal_tabular_pfn_2026-12-09.sh`.

| Setting | Value |
|---|---|
| Preset SHA-256 | `4d1e44671579b5344e2615efcd8ef1f37eb45c08a7b7beb03364472d099424e4` |
| Initialization | Stage-2 `SparseTabularCausalPFN_2026-12-09` (`checkpoint.pt` final) + frozen `TinyOncBERT`; `StructuredTemporalEncoder` from scratch |
| Encoder upgrades | `enable_presence_features=True` (per-stream presence in `_SummaryProjector`s + 16-d cross-modal presence before `out_proj`), true 4-d cross-modal inter-event clock (`cross_modal_clock_dim=4` in `CrossModalTimeline`) |
| Training mix (1,500 steps) | Phase 3a (steps 1–250): frozen tabular head + annealed `aux_z_loss` (`0.35 → 0`) & `learned_gate_floor` (`0.20 → 0`). Phase 3b (steps 251–1500): `50%` 8-family tabular replay, `25%` Stream-B informative-presence longitudinal episodes across all **31 non-empty modality subsets** of `{notes, labs, vitals, encounters, pros}` (including `pros`-only, `labs`-only, `longitudinal_no_pros`, `notes`-only) with nonlinear/interacting presence/burst/dropout/collider equations, `25%` Stream-A `mmai_v23` episodes (`artifacts/mmai_v23_multimodal_cache`) with independent-sign unmeasured confounding + MCAR/collider note thinning + 10-d note cadence (`v23_note_presence_prob=0.35`), `--detach-head-on-notes-only`, `tabular_lr = 2e-5`, `anchor_weight = 2e-4` |
| Evaluated checkpoint | **Final checkpoint** (`checkpoint.pt` at step `1,500`); **`select_best_checkpoint=False`** (no validation or heldout checkpoint selection) |

### A5. Endpoints, multiplicity control, subgroups, and equity strata

Evaluated per test arm (`test_iid` and `test_shift`) on primary cells using
equal cohort weights and two-stage cluster bootstrap (`corpus → draw`, `n_boot =
2000`):

* **Primary endpoints** (Holm-Bonferroni adjusted across the primary endpoint
  family per arm in `oci/evaluation/sealed_report.py`):
  * **`P1`**: Pooled heterogeneity skill (`pooled_het_skill` > 0) for each
    foundation model (`SparseTabularCausalPFN_2026-12-09`,
    `MultimodalTabularPFN_2026-12-09`).
  * **`P2`**: Paired `cate_rmse` difference (`model − causal_forest_explicit`)
    for each foundation model against the primary classical comparator.
  * **`P4`**: Paired `cate_rmse` difference (`model − reference:zero`) for each
    foundation model against the zero-effect reference.
* **Pre-registered secondary slices (reported without pooling with primary):**
  * **Generator slices:** `notes_only`, `longitudinal`, `longitudinal_no_pros`,
    `pros_only`.
  * **Mechanism-family subgroups:** `V`, `S`, `L`, `E1`, `E2`, `P1_burst`,
    `P2_dropout` (incl. `P2_pro_only`), `P3_cross`.
  * **Context-size curves:** `N ∈ {100, 200, 400, 800, 2000, 5000}`.
  * **Secondary non-primary cells:** `secondary_mnar` (true & identified ITE),
    `secondary_latent` (true & identified ITE), `secondary_positivity` (inside
    & outside overlap).
  * **SES-barrier equity strata** (query rows partitioned on primary cohorts):
    `equity_ses_low` (`ses_barrier_score == 0`) vs. `equity_ses_high`
    (`ses_barrier_score >= 2`), reporting `cate_rmse`, `ate_bias`, `ate_abs`,
    `pred_mean`, and `false_het_sd` (on null draws) to surface differential bias,
    calibration drift, or spurious heterogeneity by socioeconomic barrier level.
  * **Post-unseal oracle-covariate ceilings** (test tier only after `unseal`):
    `documented` (`benchmarks/sealed_ceiling_documented_2026-12-09.json`,
    adding generic `patient_summary_vector` + `patient_presence_vector` + 26-d
    note cadence) and `engineered`
    (`benchmarks/sealed_ceiling_engineered_2026-12-09.json`, full mechanism
    derived/presence features).

---

## Part B: Frozen hashes (populated after validation, before test generation)

*To be filled in after `SparseTabularCausalPFN_2026-12-09` and
`MultimodalTabularPFN_2026-12-09` finish training, `heldout_2026-12-09`
`validation` is generated and scored, and baseline hyperparameters in
`benchmarks/baseline_hparams.json` and `benchmarks/baseline_hparams_explicit.json`
are frozen.*

| Item | SHA-256 |
|---|---|
| `SparseTabularCausalPFN_2026-12-09/checkpoint.pt` | *pending training* |
| `MultimodalTabularPFN_2026-12-09/checkpoint.pt` | *pending training* |
| `benchmarks/baseline_hparams.json` | *pending validation tuning* |
| `benchmarks/baseline_hparams_explicit.json` | *pending validation tuning* |
| `artifacts/heldout_2026-12-09/validation/manifest.json` | *pending validation generation* |
| `heldout_bench/FREEZE.json` | *pending spec freeze* |

---

## Deviation log

| Date | Deviation | Reason and safeguards |
|---|---|---|
| 2026-12-09 | Superseded the prior two-run (`run1`/`run2`) pre-registration with this single-run `sealed_2026-12-09` protocol prior to any `heldout_2026-12-09` test-arm generation or unsealing | Expanded both training priors and the benchmark to cover exhaustive partial-modality streams (including `longitudinal_no_pros` and `pros_only`), within- and cross-modal informative presence/burstiness/dropout, note-documented SES confounders/modifiers with access colliders, nonlinear/interacting functional forms, and SES equity strata; removed checkpoint selection on Stage-3 multimodal training so both foundation models evaluate their final checkpoints directly. No sealed test metrics were inspected prior to this redesign. |
