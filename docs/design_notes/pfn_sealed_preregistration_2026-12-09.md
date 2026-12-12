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

The SHA-256 of this file is recorded in `benchmarks/sealed_ledger.jsonl` by the
sealed run, and `python -m oci.evaluation.sealed unseal` refuses to unseal when
the committed file no longer has that SHA-256. The sealed run itself refuses to
start while Part B's machine-readable block is incomplete or disagrees with the
files it uses. Any change after a part is fixed is appended to the deviation log
with date and rationale.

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
3. **Classical CATE baselines** on two label-free feature suites (methods
   `baselines_explicit_multimodal` and `baselines_text_stream` of
   `benchmarks/sealed_methods_2026-12-09.json`):
   * `baselines_explicit_multimodal` (on `ExplicitMultimodalFeaturizer`,
     settings in `benchmarks/baseline_hparams_explicit.json`: arm means, the
     gradient-boosting T-, R-, and DR-learners, and the causal forest, the
     `explicit_multimodal` suite of `benchmarks/baseline_tuning_v2.json`), whose
     **`causal_forest_explicit`** is the primary classical comparator;
   * `baselines_text_stream` (on `TextStreamFeaturizer` `text_stream_v2`,
     settings in `benchmarks/baseline_hparams.json`: the nine baselines of the
     `text_stream` suite).

   Both settings files are selected by `scripts/tune_cate_baselines.py` from
   `benchmarks/baseline_tuning_v2.json` on the `heldout_2026-12-09` `validation`
   arm only, which marks them `"status": "validation_tuned"`. The files
   committed when this part was fixed are interim (`"status":
   "interim_untuned"`: the text-stream settings were tuned on the earlier
   `heldout_v1` validation arm, and the explicit settings reuse them), and the
   sealed evaluator refuses interim settings on the test tier.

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
  The timeline columns read each note's `day_from_index`, falling back to its
  ISO date (`note_timeline_day_from_index=True`).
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
| Preset SHA-256 | `eb794cd3587c246dce128025536552688f2c89598c4eaa54adc08b29e298e9bc` |
| Numerical fixes | Exact fp64 LOO ridge residuals (`loo_mode="exact"`, `loo_max_leverage=0.98`), zeroed squared channel on two-valued columns (`zero_x2_binary=True`) |
| Prior mixture (8 families) | `(0.14, 0.08, 0.14, 0.14, 0.12, 0.12, 0.12, 0.14)` adding 8th family `informative_presence_ehr` |
| `informative_presence_ehr` | 1–5 modality blocks (including single-block PRO-only tables), exhaustive MCAR + informative presence/burstiness/dropout + `Burden → Density ← Access` collider patterns, nonlinear shapes (`linear`, `quadratic`, `tanh`, `hinge`, `step`, `band`) and pairwise interactions/conjunctions in $T$, $Y_0$, and $\tau(x)$. With `presence_modality_blocks=True`, the sampled blocks (`notes`, `labs`, `vitals`, `encounters`, `pros`) decide which clinical, presence, and SES/access columns exist (causal terms only from present blocks, no block-less padding instruments), and presence/count and absent-block columns are never NaN-masked |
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
| Training mix (1,500 steps) | Phase 3a (steps 1–250): frozen tabular head + annealed `aux_z_loss` (`0.35 → 0`) & `learned_gate_floor` (`0.20 → 0`). Phase 3b (steps 251–1500): `50%` 8-family tabular replay, `25%` Stream-B informative-presence longitudinal episodes across all **31 non-empty modality subsets** of `{notes, labs, vitals, encounters, pros}` (including `pros`-only, `labs`-only, `longitudinal_no_pros`, `notes`-only) with nonlinear/interacting presence/burst/dropout/collider equations, `25%` Stream-A `mmai_v23` episodes (`artifacts/mmai_v23_multimodal_cache`) with independent-sign unmeasured confounding + MCAR/collider note thinning (format-3 cache; thinned episodes rebuild every note channel and omit the lexical SVD and TF-IDF columns) + 10-d note cadence (`v23_note_presence_prob=0.35`), `--detach-head-on-notes-only`, `tabular_lr = 2e-5`, `anchor_weight = 2e-4` |
| Evaluated checkpoint | **Final checkpoint** (`checkpoint.pt` at step `1,500`); **`select_best_checkpoint=False`** (no validation or heldout checkpoint selection) |

### A5. Endpoints, multiplicity control, subgroups, and equity strata

Evaluated per test arm (`test_iid` and `test_shift`) on primary cells using
equal cohort weights and two-stage cluster bootstrap (`world → draw`, `n_boot =
10,000`). The first-stage cluster is a patient world: a `notes_only` corpus, or
a `longitudinal` corpus together with the `longitudinal_no_pros` and
`pros_only` corpora derived from it (same patients and query rows), so every
pooled interval and p-value, including the generator slices, resamples the
three together. The sealed run records `n_boot` in its results and ledger entry
and `unseal` reuses it.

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
are tuned on `validation` and frozen.*

The JSON block below is the record (schema `oci_preregistration_part_b_v1`,
parsed by `oci.evaluation.sealed.parse_part_b`); each value is a SHA-256 or
`pending`. On the test tier, `python -m oci.evaluation.sealed` refuses to seal
while any value is `pending` or when a value disagrees with the files the run
uses:

* `checkpoint_sha256`: each scored foundation model (methods-file name) and the
  `checkpoint.pt` its adapter loads;
* `file_sha256`: repository files, namely both baseline-settings files (which
  must also carry `"status": "validation_tuned"`) and `heldout_bench/FREEZE.json`
  (which every scored test arm's manifest must carry as its `freeze` record);
* `arm_manifest_sha256`: the `validation` arm's `manifest.json` under the export
  root (`artifacts/heldout_2026-12-09/validation/manifest.json`).

```json
{
  "schema_version": "oci_preregistration_part_b_v1",
  "checkpoint_sha256": {
    "SparseTabularCausalPFN_2026-12-09": "pending",
    "MultimodalTabularPFN_2026-12-09": "pending"
  },
  "file_sha256": {
    "benchmarks/baseline_hparams.json": "pending",
    "benchmarks/baseline_hparams_explicit.json": "pending",
    "heldout_bench/FREEZE.json": "pending"
  },
  "arm_manifest_sha256": {
    "validation": "pending"
  }
}
```

---

## Deviation log

| Date | Deviation | Reason and safeguards |
|---|---|---|
| 2026-12-09 | Superseded the prior two-run (`run1`/`run2`) pre-registration with this single-run `sealed_2026-12-09` protocol prior to any `heldout_2026-12-09` test-arm generation or unsealing | Expanded both training priors and the benchmark to cover exhaustive partial-modality streams (including `longitudinal_no_pros` and `pros_only`), within- and cross-modal informative presence/burstiness/dropout, note-documented SES confounders/modifiers with access colliders, nonlinear/interacting functional forms, and SES equity strata; removed checkpoint selection on Stage-3 multimodal training so both foundation models evaluate their final checkpoints directly. No sealed test metrics were inspected prior to this redesign. |
| 2026-12-09 | A5: corrected the bootstrap count from `n_boot = 2000` to `n_boot = 10,000` | 10,000 is the evaluator's default (`DEFAULT_N_BOOT`) and the value `docs/pfn_evaluation.md` documents; the smallest bootstrap p-value, `2 / (n_boot + 1)`, must leave room for Holm adjustment over the primary family. The sealed run now records `n_boot` in its results and ledger entry, the test tier refuses any other value, and `unseal` reuses the recorded value. No `heldout_2026-12-09` cohort had been scored. |
| 2026-12-09 | A5: the first bootstrap stage resamples patient worlds rather than corpora; a `longitudinal` corpus and the `longitudinal_no_pros` and `pros_only` corpora derived from it form one cluster | The derived corpora reuse the parent corpus's world, patients, and query rows, so as separate clusters they would be counted as independent evidence and narrow every pooled interval and p-value. Corpora keep their own draws, which are resampled within the world. Correction made before any `heldout_2026-12-09` cohort was scored. |
| 2026-12-09 | A1: named the baseline suites as in `benchmarks/sealed_methods_2026-12-09.json` (`baselines_explicit_multimodal`, `baselines_text_stream`); the explicit suite holds the five baselines of `benchmarks/baseline_tuning_v2.json`'s `explicit_multimodal` suite (the four elastic-net baselines run only on the text-stream suite); the committed settings files are marked interim (`"status": "interim_untuned"`) | Neither settings file had been tuned on `heldout_2026-12-09` (no validation arm existed when Part A was fixed): the text-stream settings come from the earlier `heldout_v1` validation arm and the explicit file copied them, including four elastic-net baselines the tuning grid leaves out on that suite. The sealed evaluator now refuses settings without `"status": "validation_tuned"` on the test tier, and Part B records both files' SHA-256s after tuning. |
| 2026-12-09 | Part B is a machine-readable JSON block that the sealed run verifies (checkpoints, baseline-settings files, the validation manifest, `heldout_bench/FREEZE.json`); `unseal` re-hashes this file against the ledger | Enforces the protocol stated above in code rather than by procedure. Part B was still pending. |
| 2026-12-09 | A run-1 sealed result on the earlier `heldout_v1` benchmark exists under the sealed root (`$OCI_HELDOUT_ORACLE_ROOT`); it has never been read by anyone and is not part of the single-run `sealed_2026-12-09` protocol (disposition to be decided) | Recorded so that the existence of an earlier sealed result is on file. `sealed_2026-12-09` scores only the `heldout_2026-12-09` test arms, and its `unseal` reads only the `sealed_2026-12-09` results file. |
| 2026-12-09 | A3: added `presence_modality_blocks=True` to `SparseTabularCausalPFN_2026-12-09` (preset SHA-256 `ae895e62…` → `eb794cd3…`) | `n_blocks` only appended a few all-zero columns, so every study held every column group, and the study-wide missingness injection masked presence counts in about 98% of the family's studies, contradicting A3's 1–5 modality blocks and single-block PRO-only tables. The fix is behind a `PriorConfig` field whose default reproduces the earlier family exactly; the other seven families and the archived presets sample identically (their preset SHA-256s change only because the resolved prior lists the new field). No `heldout_2026-12-09` data was inspected. |
| 2026-12-09 | Benchmark mechanisms (`heldout_bench/mechanisms.py`, [benchmark specification](heldout_benchmark_spec_2026-12-09.md) §2–§4): continuous modifier forms read count and day sources on the `log1p` scale and log-scaled sources on the `log` scale, winsorize them (and `interact` products) at the corpus 5th/95th percentiles, and map them onto `[0, 1]`; the effect solver's link-scale effect scale is capped at `MAX_EFFECT_SCALE = 6` (`\|τ\| ≤ 12` on the logit scale); a forced treatment-only column (the instrument roles of `P1_burst` and `P2_dropout`, and the treatment-only cases of `E1`, `E2`, `P2_pro_only`, and `P3_cross`) no longer enters the outcome equation. The specification now describes cadence as driven by latent burden and the documented `ses_barrier_score` (a measured confounder, prognostic variable, or treatment-only cause, not a collider) and `E1`'s modifier as clinical on the logit scale only (SES and cadence still move the risk-difference ITE through baseline risk); in the superseding row above, "access colliders" reads "burden- and SES-driven cadence" | In about 10% of presence-class draws the top 1% of patients held more than half of the true-ITE variance (unbounded counts and ratios such as `lab_cadence_ratio` scaled by their 5th–95th percentiles), logit-scale effects reached about 42, and every forced treatment column also entered the outcome, so the instrument and treatment-only roles never occurred (0 of 240 draws). The specification described a `Burden → Density/Burst ← Access` collider that the generator does not implement: latent access reaches the data only through documented SES barriers, and every primary mechanism's $T$ and $Y$ are functions of documented columns. `tests/test_heldout_bench_mechanism_validity.py` checks the bounds and roles. No `heldout_2026-12-09` arm had been generated. |
| 2026-12-09 | A2: the 16 note-timeline columns of `multimodal_presence_2026-12-09` read each note's `day_from_index` (falling back to its ISO date) through `ExplicitFeatureConfig.note_timeline_day_from_index=True`; every other feature preset, the `mmai_v23` cache builder, and `extract_note_timeline_features`' default read ISO dates only | Reading `day_from_index` changed the span and recent-note columns for every row without ISO dates, including those of the archived feature presets and of `MultimodalTabularPFN_2026-12-03`. The flag's default reproduces the earlier features exactly. The `MultimodalTabularPFN_2026-12-09` preset and its SHA-256 are unchanged. No `heldout_2026-12-09` data was inspected. |
| 2026-12-09 | A4: a thinned Stream-A (`mmai_v23`) episode rebuilds the note stream, note cadence, SentKM (sentences of the retained notes), NumKM (mentions of the retained notes, with note positions recomputed), and all 16 timeline columns from the retained notes, and omits the lexical SVD and TF-IDF columns. Thinning needs a format-3 `mmai_v23` cache (per-note provenance sidecars) and `v23_include_note_cadence=True`; training refuses otherwise, and both settings enter the resume check | Thinning previously reached only the note stream, cadence, and the note-count column, so SentKM, NumKM, TF-IDF, and timeline columns 1–15 still described notes the episode treated as unrecorded. The cache stores lexical counts per patient, not per note, so the lexical columns cannot be rebuilt exactly and are left out of thinned episodes. Episodes with `v23_note_presence_prob = 0` (including the archived `MultimodalTabularPFN_2026-12-03` recipe) are unchanged. The `MultimodalTabularPFN_2026-12-09` preset and its SHA-256 are unchanged; its training has not started. |
| 2026-12-11 | A5 and the benchmark records ([benchmark specification](heldout_benchmark_spec_2026-12-09.md) §1, §3, §5; [`record_realism_targets_2026-12-11.md`](record_realism_targets_2026-12-11.md)): `notes_only` corpora are derived from the rendered `longitudinal` corpora (the same patients and notes, every structured stream empty, the table what the notes state) instead of rendered separately, so a patient world is a `longitudinal` corpus together with the `notes_only`, `longitudinal_no_pros`, and `pros_only` corpora derived from it. The records now carry telephone, portal, nursing, and social-work notes and composed notes (narrative, copied-forward, and imported sections) at about 35 notes and 12,000 words per patient at the median, and the documented columns add six contact-cadence columns | Rendering `notes_only` separately would double the writer's cost for longer records. As a derived corpus it reuses the parent's patients and query rows, so it must share the parent's cluster for the reason given in the A5 row above. No `heldout_2026-12-09` arm had been rendered at the new design (the earlier pilot was superseded) and no cohort had been scored. |
| 2026-12-10 | The prior rounds (`python -m oci.rounds`, [protocol](prior_rounds_protocol.md)) reuse the `heldout_2026-12-09` corpora: `python -m heldout_bench.cli add-draws` appends program-mechanism draws (`"draw_source": "program"`, named `{prefix}{program_sha256[:12]}_d{k:02d}`) to the `validation` arm (a round's val split), `test_iid` (its test split), and `test_shift` (the rounds' reserve), and re-finalizes each arm's `manifest.json`. `sealed_2026-12-09` still scores designed draws only: `HeldoutInputReader` leaves program draws out unless a caller names their prefix, so its cohort list is unchanged. The designed draws of `test_iid` and `test_shift` are also part of the rounds' sealed reserve (runs `prior_reserve_round_NN`, unsealed only on the user's explicit request). The rounds protocol supersedes this single run for model development: its test tier is not run, so the designed `test_iid` and `test_shift` draws are scored only inside the reserve and stay sealed until the user unseals the reserve. Its validation-tier tooling (visible validation scoring, `scripts/tune_cate_baselines.py`) still reads designed draws only. Part B stays pending; the `validation` manifest it would pin changes whenever a round adds val draws | No `heldout_2026-12-09` test arm had been generated or unsealed, and no cohort had been scored. Program draws leave the designed draws' labels, oracles, and episode entries as they were (`add-draws` appends entries to each corpus's `episodes.json` and rewrites `corpus.json` and the manifest); `tests/test_rounds_heldout.py` checks that the single-run cohort list is identical before and after `add-draws`. Reserve runs keep their results under the sealed root and print counts and hashes only, so scoring the reserve does not reveal `sealed_2026-12-09` test metrics. |
| 2026-12-11 | A1 baselines: the context-only preprocessing (`ContextPreprocessor`, now `context_preprocessor_v2`) selects each column's missingness indicator independently of the variance of its observed values (an indicator enters, centered and scaled by context statistics, whenever the column is missing on some but not all context rows), keeps indicator indices in the original column space, checks the query column count, and gives every learner one constant zero column when a context has no usable value or indicator. Each baseline suite's recorded identity carries `"preprocessing": "context_preprocessor_v2"` with `format_version` 2, and `scripts/tune_cate_baselines.py` records the version and refuses to reuse predictions made under another | Under the earlier preprocessing a column that was constant where observed but informatively missing lost its indicator, and a context in which every column was dropped gave a zero-column matrix on which the T-, R-, and DR-learners and the causal forest raised. The baselines' predictions change wherever such a column occurs, so earlier predictions never resume under the new identity and earlier tuning reports are not reused. The settings files and their `status` are unchanged; the validation-tier tuning, still pending, runs under the new preprocessing. No `heldout_2026-12-09` cohort had been scored. |
