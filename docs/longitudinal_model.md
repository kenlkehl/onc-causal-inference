# Longitudinal causal model

The model estimates the study-defined binary outcome risk for the same patient under
control and treatment, along with predictive uncertainty and propensity scores. It
conditions all estimates on an observational cohort from the same study. Training
episodes supply the known risks under both arms (and treatment propensities) for query
patients. Inference takes observed treatment and outcome for context patients and only
pretreatment (or index-day) histories for query patients.

## Patient and study encoders

Each note passes through a pretrained Hugging Face text encoder — by default
**TinyBERT** (`huawei-noah/TinyBERT_General_4L_312D`, 4 layers, 312 hidden dim,
14.5M parameters), enabling studies up to 10,000 context patients on a single H200.
Pass `--note-model` to swap in another bidirectional encoder (e.g., `prajjwal1/bert-tiny`
or `emilyalsentzer/Bio_ClinicalBERT`) or a causal decoder (e.g.,
`LiquidAI/LFM2.5-230M-Base`, pinned at revision
`9d2be5519834990d30996f878b6771cccbd24f2c`). Rather than crushing an entire note into a
single mean-pooled vector, a trainable token pooler extracts `--note-slots` (default 8)
**multi-query attention-pooled concept vectors** alongside **masked max-pooled** (preserving
rare single-sentence findings regardless of note length) and **token-weighted mean-pooled**
representations over the backbone's contextualized token hidden states. Notes longer than the backbone's `max_position_embeddings` (512 for TinyBERT) are split
into lossless overlapping windows (32-token overlap, clamped to half the window body on
smaller backbones) and aggregated via exact cross-window log-sum-exp attention, global
max, and token-weighted mean rather than truncated; empty notes raise
`SemanticTruncationError`. Activation checkpointing trades computation for memory, and
`--note-batch-size` (default 64; overridable at `evaluate` and `predict` time) controls the
microbatch size.

Each lab panel encodes canonical CBC/BMP/CMP components with fixed reference scales,
an `asinh` transform, and presence indicators. Additional real-EHR panels, components,
or alternative units are encoded through open-vocabulary hashed embeddings rather than
rejected. Vital signs use fixed `asinh` numeric projections and presence indicators.
Encounters combine mean-pooled learned embeddings of setting, exact ICD-10-CM and CPT
codes, and 3-character clinical category prefixes across 4,096 hash buckets, plus a
projected `log1p(code_count)` term so norms remain stable on real EHR encounters with
many codes.

Each submitted PRO form encodes the 11 canonical adult PRO-CTCAE v1.0 items via a
presence indicator and four cumulative ordinal thresholds (accepting both integers and
Parquet-promoted integer-valued floats `0.0..4.0` while rejecting fractional or out-of-range
values), while additional PRO-CTCAE items or other instruments (such as EORTC QLQ-C30) map
into open-vocabulary hashed embeddings.

Five modality-specific transformers summarize the five modalities using a learned
clock embedding of `log1p(-day_from_index)`, `log1p(elapsed_days)`, and a first-event
indicator (accepting events on or before the index day, `day_from_index <= 0`, with
`delta_years` optional for real EHR tables). Clinical notes combine their temporal
`EventTransformer` slots with cross-note max-pooled attention and token representations so
findings documented at an earlier visit are never diluted across a long chart; passing
`--per-slot-note-temporal` upgrades this residual to preserve per-slot longitudinal
progression (`max`, `latest`, `latest - first` delta, and learned timestamp-conditioned
attention across visits) independently for every note concept slot. Labs, vitals, PROs,
and encounters each pair their `EventTransformer` summary with an explicit per-modality
longitudinal trajectory summary (`latest`, `mean`, `asinh` OLS slope per year, observation
flags, recency, and utilization counts) so clinical trends such as creatinine slope and
annualized weight loss are preserved directly. A cross-modal timeline transformer also
attends jointly over all chronologically aligned events across all five modalities to
produce a visit-aligned fused token (default `event_width=128`, `event_layers=2`).

To avoid the zero-gradient cohort-mean plateau of pure attention PFNs, `CausalStudyModel`
uses a **hybrid differentiable in-context orthogonalized R-learner plus residual two-way
CausalPFN head**:

1. **Differentiable in-context LOO-CV R-learner.** Patient slots project into dedicated
   note and structured subspaces (`--solver-dim`, default 64) standardized over the context
   cohort. Optionally, `--lexical-dim K` (default 0; e.g. `128`) appends the top-$K$
   unsupervised study-adaptive SVD components of each patient's hashed pretreatment note
   1–3grams, and `--sentence-concept-dim K` (default 0; e.g. `128`) appends per-patient
   maximum cosine similarity against $K$ unsupervised, permutation-invariant spherical
   k-means prototypes over deduplicated context note sentences (both fitted strictly on the
   context cohort in `float32` and weighted by learned scalars) so paraphrased and
   realistic clinical notes do not dilute rare or unseen findings across whole-note
   pooling or fixed slot capacity. Inside `condition()`, exact closed-form Cholesky leave-one-out
   cross-validated Ridge fits estimate propensity $\hat{e}(x)$ and marginal outcome
   $\hat{m}(x)$ (strictly in `float32`), then fit the orthogonalized Robinson R-learner
   $(Y - \hat{m}^{(-i)}(X)) \sim (T - \hat{e}^{(-i)}(X)) \cdot [1, \phi(X)]$ for
   $\hat{\tau}(x)$ with separate learnable penalty grids (`--ridge-grid-size`, default `5`;
   use `7` with wider solvers to extend the upper CATE penalty ceiling to `~22,000`). Passing
   `--block-ridge` expands each Cholesky LOO-CV fit into a 2D grid over `(\lambda, \text{text\_mult})`
   so propensity, outcome, and CATE independently shrink high-dimensional text blocks relative to
   structured trajectory features whenever text is noisy or `N` is small. Query
   patients receive point
   estimates $(\hat{y}_0, \hat{y}_1, \hat{e})$ together with exact Bayesian query leverages
   $(h_m, h_\tau, h_e)$, which parameterize the centered log-odds prior over the 129-bin
   sinh histogram and send coherent patient-level gradients back into the encoder and note
   backbone from step 1.
2. **Residual two-way CausalPFN study layers.** Two alternating within-patient slot
   attention and context-only cross-patient sample attention layers (`study_width=192`,
   `study_layers=2`) add a learned residual refinement to the outcome histogram and
   propensity logits while preserving strict query independence and permutation invariance
   in context order.

Inference computes context solver fits and attention memories once and reuses them across
both arms, propensity queries, and all query batches.

## Binary outcome, propensity, and loss

For arm $t \in \{0, 1\}$, let $n_t$ be the number of context patients in that arm and
$k_t$ the number of observed events. Define $p_t = (k_t + 0.5)/(n_t + 1)$ and
$s_t = \sqrt{p_t(1-p_t)}$. Context tokens observe $(y - p_t)/s_t$ alongside
$\text{logit}(p_t)$ and $\log(1 + n_t)$.

The outcome head predicts a 129-bin histogram over centered log-odds offsets
$\delta = \text{logit}(\text{risk}) - \text{logit}(p_t)$ on a non-uniform
$\sinh$-warped grid spanning $[-6, +6]$ logits (concentrating resolution in
$[-2.5, +2.5]$ logits while covering extreme risks). During training, the objective
combines:

1. Local-width Gaussian-smoothed histogram cross-entropy on both oracle arm risks
   (`true_y0`, `true_y1`).
2. Direct CATE mean-squared error on $(\hat{p}_1 - \hat{p}_0) - (p_1 - p_0)$ weighted
   by `--cate-loss-weight` (default 2.0).
3. Propensity binary cross-entropy from a treatment-masked query head against
   `true_treatment_prob` weighted by `--propensity-loss-weight` (default 0.5).

During inference, the histogram yields both the posterior mean and standard deviation
(`risk_control`, `risk_treated`, `risk_control_sd`, `risk_treated_sd`), the
`risk_difference`, the estimated `propensity_score`, and an `outside_overlap` flag
when propensity falls outside $[0.05, 0.95]$.

## Studies used for training

A training episode has three levels.

1. **Design.** A frozen LLM-authored design lists the cancer population, treatment
   comparison, binary endpoint and time horizon from its seed question, plus candidate
   variables and permitted causal roles. The bundled Nemotron bank contains 5,000
   designs spanning 100 questions and 20 cancers (4,000 train, 1,000 held-out, including
   three cancers absent from training). Colliding chart statements within a design are
   deduplicated automatically at study-draw time. [Generation record and replay instructions](nemotron_design_bank.md)
2. **Study.** Each step samples a training design uniformly, draws permitted roles
   (capping wide designs to a sparse active subset of at most 16 causal variables while
   keeping all remaining candidates in the record as distractors, and preventing
   all-unused draws), samples linear/threshold/quadratic terms plus bounded pairwise
   treatment and outcome interactions, and calibrates linear-predictor SDs and
   intercepts by Monte Carlo so treatment propensities and event rates stay well-behaved
   across widths 3–100.
3. **Patient.** Python samples disjoint context and query patients under the same study
   equations, coupling overlapping chart findings to simulated physiology, correlating
   other findings with patient burden, and varying note framing and positive-only
   charting (`--augment-notes`) so the encoder adapts to real-EHR documentation patterns.
   Supply `--paraphrase-bank PATH` on `train` or `evaluate` (built via
   `python -m synthetic_data.cli paraphrase-bank`) to replace single-template finding
   sentences with LLM-authored clinical paraphrases, varied ECOG phrasings, and
   multi-section oncology note scaffolds while preserving exact paired causal ground truth.

The checkpoint writes the design bank once to `design_bank.json.gz` beside
`checkpoint.pt` (verified by SHA-256) rather than duplicating it inside every
checkpoint.

## Train, resume, and evaluate

From the repository root, with the project dependencies installed, run:

```bash
# Single-stage training across log-uniform N_ctx = 100..10,000 with wide neural +
# study-adaptive lexical SVD + per-slot longitudinal note temporal pooling
python -m oci.longitudinal.cli train --run-dir artifacts/longitudinal_run \
  --note-slots 16 --per-slot-note-temporal --solver-dim 256 --lexical-dim 128 \
  --ridge-grid-size 7 --steps 1200 --grad-accum-steps 8 \
  --min-context-size 100 --context-size 10000 --context-size-sampling log_uniform \
  --query-size 64 --note-batch-size 256 --note-grad-patients 128 --num-workers 16 \
  --lr 4e-4 --note-lr 2e-5 --lr-scheduler cosine --warmup-steps 30 \
  --eval-every 100 --eval-studies 32 --eval-context-size 5000 --device cuda

python -m oci.longitudinal.cli evaluate --run-dir artifacts/longitudinal_run \
  --studies 1000 --context-size 5000 --query-size 64 --note-batch-size 512 \
  --num-workers 16 --seed 42 --device cuda
```

For a ready-to-run H200 launcher covering single-stage training (`N_ctx = 100..10,000`)
followed by the 1,000-design `N_ctx = 5,000` evaluation, use
`scripts/run_longitudinal_single_stage_h200.sh`.

`--context-size-sampling log_uniform` samples variable context sizes evenly across orders
of magnitude between `--min-context-size` and `--context-size` (default `uniform`), and
`--eval-context-size` decouples mid-training evaluation cohort size from the maximum
training context size. `resume` accepts curriculum overrides (`--min-context-size`,
`--context-size`, `--context-size-sampling`, `--query-size`, `--grad-accum-steps`, `--lr`,
`--note-lr`, `--eval-every`, `--eval-studies`, `--eval-context-size`,
`--freeze-note-backbone` / `--no-freeze-note-backbone`, `--note-grad-patients`, and
`--num-workers`). To scale to large contexts (`N = 100–10,000`) without backpropagating
through the note backbone on tens of thousands of context notes per step:

- `--freeze-note-backbone` runs the note LLM in fast `no_grad` mode (4× larger note
  microbatches, no activation checkpointing) while training all downstream modality and
  study layers; `resume --no-freeze-note-backbone` unfreezes it cleanly with the saved
  optimizer groups intact.
- `--note-grad-patients K` backpropagates through the note LLM on all query patients
  plus `K` randomly sampled context patients per episode while encoding the remaining
  context notes under `no_grad` (all downstream modality and study layers still receive
  full gradients across every patient).
- `--num-workers W` runs CPU study simulation in a spawned background process pool,
  overlapping episode generation with GPU compute in exact deterministic order.

AdamW starts the note encoder at `--note-lr 1e-5` (default `--backbone-weight-decay 0.0`)
and the downstream layers at `--lr 3e-4` (`--weight-decay 0.01` on 2D+ weight matrices
only; biases, LayerNorms, embeddings, and summary tokens receive zero weight decay).
`--precision auto` enables `bfloat16` autocast on supported CUDA GPUs while keeping
master weights and losses in `float32`. `--lr-scheduler` supports `constant`, `linear`,
and `cosine` with optional `--warmup-steps`. Every step appends structured JSON metrics
to `metrics.jsonl` in `--run-dir`; `--eval-every` runs periodic held-out scoring and
writes `best_checkpoint.pt`.

Evaluation reports `risk_rmse`, `risk_brier`, `propensity_rmse`, `cate_rmse`,
`ate_rmse`, `ate_bias`, `cate_pearson`, `cate_spearman`,
`mean_within_study_cate_pearson`, three baselines (`arm_mean_cate_rmse`,
`zero_cate_rmse`, and an observational LOO-CV structured-feature Ridge T-learner
`linear_t_learner_cate_rmse`), stratification `by_width` and `by_generalization`
(`unseen_cancer` vs `seen_cancer_new_question`), and per-design RMSE. For evaluations of
50 or more studies, periodic elapsed/ETA progress is printed to `stderr` while `stdout`
remains pure JSON. Pass `--eval-cohort PATH` (repeatable) to evaluate on materialized
Parquet cohorts such as LLM-rendered studies.

## Predict

```bash
python -m oci.longitudinal.cli predict --run-dir artifacts/longitudinal_run \
  --context labeled_patients.parquet --queries new_patients.parquet \
  --output predictions.parquet --note-batch-size 32
```

Both input files use `patient_id` and sequence columns for `notes`, `labs`,
`encounters`, `vitals`, and optional `pros`. Events may occur on or before the index
day (`day_from_index <= 0`), and `delta_years` is optional. Every note needs a day: either
every note of a patient carries `day_from_index`, or every note carries an ISO `date`
(`YYYY-MM-DD`, read as days before the patient's latest note); the note encoder refuses other
patients (`compute_note_days` in `oci/longitudinal/note_numbers.py`) rather than invent days,
and refuses a note with `day_from_index > 0` (after the index day). The note timeline and
cadence columns read their days by the same rule (`note_relative_days`).
Context also requires
`treatment_indicator` and `outcome_indicator`. Patient IDs must be unique within each
file and disjoint across files; context and query files may use different Arrow ID
types. Output columns are `patient_id`, `risk_control`, `risk_treated`,
`risk_difference`, `risk_control_sd`, `risk_treated_sd`, `propensity_score`, and
`outside_overlap`. If either arm has fewer than five context patients, `predict` warns
on `stderr`.

## Predict with a Stage 3 multimodal PFN

Use this command with a trained `MultimodalTabularPFN` run directory containing
`checkpoint.pt`. Pass `--use-best` to load `best_checkpoint.pt` or
`--backbone-path /path/to/tinyoncbert` if the frozen backbone moved.

```bash
python -m oci.longitudinal.multimodal_pfn predict \
  --run-dir artifacts/prior_rounds/round_01/MultimodalTabularPFN_programs_round01 \
  --context labeled_patients.parquet --queries new_patients.parquet \
  --output predictions.parquet --device cuda --low-memory --batch-size 128
```

* Request [patient-level intervals](patient_intervals.md) with
  `--ci-resamples 1000`. Resampling keeps each patient's entire chart together.
  Frozen patient encodings stay in host memory. A narrow interval can miss
  the true effect when the model is biased.
* Supply one row per patient with a unique `patient_id`. The two files must
  have disjoint IDs. Use pretreatment event lists in the longitudinal format
  above. The supported columns are `notes`, `labs`, `encounters`, `vitals`
  and `pros`. Missing modalities are treated as empty. Each file needs at
  least one modality. Pass `--notes-only` to use the notes-only model path.
* The context file needs binary `treatment_indicator` and `outcome_indicator`
  and both treatment groups. The reader ignores any query labels.
* The new Parquet file preserves query order and IDs and includes
  `risk_control`, `risk_treated`, `risk_difference` (treated minus control),
  `risk_control_sd`, `risk_treated_sd`, `propensity_score` and `outside_overlap`.
  The flag indicates a predicted probability of treatment below 0.05 or above
  0.95. The SDs describe each arm separately. The command skips cross-fitting
  and produces patient predictions only. Choose a new output path each time.

### GPU memory and numerical agreement

The default runs the standard forward pass. `--low-memory` keeps the large
embedding tables and intermediate study states in system RAM. The GPU processes
note embeddings in blocks and study attention in groups of patients and feature
slots. Each attention calculation still uses all context patients as keys.
Feature fitting uses only the context. The checkpoint's note retention rules apply.

* Start with `--low-memory` alone. Its default attention batch size is 128.
  Lower `--batch-size` to 64 or 32 for smaller attention blocks. The full
  regression fits, feature indices and attention keys still grow with the study.
  Host memory grows with chart length and cohort size. There is no fixed VRAM cap.
* The temporal encoder keeps the checkpoint's batch size for numerical
  consistency. If very long histories exhaust memory during this step, add
  `--temporal-batch-size 128` to cap this separately. Mixed-precision rounding
  can change learned features and predictions when this setting changes.
  Even with the default, attention kernels can round differently and near-ties
  in large sentence pools can change which examples are clustered. Use the same
  settings across comparisons and check agreement on a representative subset.
* For repeated in-process evaluations, pass `inference_batch_size=128` to
  `oci.evaluation.sealed_fm_methods.MultimodalTabularPFNMethod`. It reuses
  patient encodings in RAM within a corpus. The one-shot command releases
  per-patient cache entries after merging them. Neither writes a patient
  cache to disk.

## Explicit Multimodal Composition (`ExplicitMultimodalFeaturizer`) and Stage-3 Pre-Training (`MultimodalTabularPFN`)

In addition to end-to-end `CausalStudyModel` training, `oci/longitudinal/multimodal_pfn.py`
provides two **zero-shot** multimodal causal foundation-model architectures built on top of
frozen `TinyOncBERT` (`artifacts/tinyoncbert_6l_384d`) and `SparseTabularCausalPFN`
(`oci.tabular_pfn`):

1. **Zero-Shot Explicit Multimodal Composition (`extract_explicit_features` / `ExplicitMultimodalFeaturizer`):**
   Converts each study's longitudinal records strictly on context rows into an unmixed
   tabular matrix and runs a single zero-shot forward pass of a frozen `SparseTabularCausalPFN`
   with zero multimodal training.
   - **Production preset (`multimodal_presence_2026-12-09`):** `220`-d `patient_summary_vector` +
     **`64`-d `patient_presence_vector`** (48-d within-modality counts/burstiness/gaps/recency/dropout
     across `labs`, `vitals`, `encounters`, `pros` plus acute inpatient/ED streaks, and 16-d
     cross-modal multi-modality burst/asymmetry stats) + **always-on `26`-d note timeline & cadence**
     (`extract_note_timeline_and_cadence_features`) + `256`-d balanced `SentKM` + `128`-d `[MASK]`-anchored
     `NumKM` (`tau = 0.70`) + `192`-d context-only correlation-deduplicated clinical TF-IDF (`max_corr = 0.60`).
     Handles every partial modality subset cleanly (`notes_only`, `longitudinal`, `longitudinal_no_pros`,
     `pros_only`, `labs_only`). Its note-timeline columns (span, notes in the last 90 and 180 days) read
     every note's `day_from_index`, or every note's ISO `date`, by the note encoder's rule
     (`ExplicitFeatureConfig.note_timeline_day_from_index=True`; `note_numbers.note_relative_days`);
     every other preset, including
     `sent_256_num_128_tfidf_192` of the archived `MultimodalTabularPFN_2026-12-03` recipe, reads ISO
     dates only, as its checkpoints were trained. The note encoder and the timeline and cadence
     columns refuse a patient with a note without a usable day; `precompute_cohort_raw_features`
     takes `undated_note_days="synthetic_spacing"` (the 30-day fill) for callers that flag such
     results.
   - **Presence features use pretreatment events only:** `patient_presence_vector`,
     `modality_presence_stats`, `day_presence_stats`, `acute_encounter_presence_stats`,
     `cross_modal_presence_vector`, and `note_cadence_stats` raise `ValueError` on any event with
     `day_from_index > 0`, as `event_times` does.
   - **Note units: clauses or 64-token chunks (`ExplicitFeatureConfig.note_chunk_tokens`).**
     With the default `0`, the `SentKM` and `NumKM` units are clauses: the pieces between line
     breaks, `"; "`, a period before whitespace that does not follow a digit, and `" - "`, each
     encoded at `sent_max_length = 96` tokens. Text past the 96th token of a long clause is cut,
     and the per-patient `max_sentences = 320` cap (balanced across notes, most recent first,
     alternating each note's tail and head, deduplicated within each note) keeps about half of a
     long chart's text. The `multimodal_presence_chunks64_2026-12-10` preset (the
     `multimodal_presence_2026-12-09` columns with `note_chunk_tokens = 64`) packs consecutive
     clauses of a note into chunks of at most 64 TinyOncBERT tokens, special tokens included
     (`oci/longitudinal/note_chunks.py`). A chunk is the note's own text from its first clause to
     its last, separators included, so every letter and digit of a note lands in exactly one
     chunk; a clause longer than the budget is split between words, and a single word longer
     than the budget stays whole. Chunks go through the same balanced 320-unit selection, the
     sentence and `[MASK]`-template encoders never truncate (a text longer than
     `sent_max_length` is encoded in consecutive windows: the token-weighted mean of the windows'
     pooled embeddings, and the `[MASK]` anchors of every window), and numbers are parsed clause
     by clause within each chunk (`chunk_number_mentions`). On the Stream-A `mmai/v23` charts the
     selected chunks hold 96% of the note text (clauses: 46%); on the `heldout_2026-12-09` pilot,
     all of it. The archived `MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10` recipe
     uses this preset.
   - **Long records (`multimodal_presence_chunks64_rich_2026-12-11`).** The
     `multimodal_presence_chunks64_2026-12-10` columns, set up for records of about 35 notes and
     12,000 words per patient (`docs/design_notes/record_realism_targets_2026-12-11.md`):
     - *Every chunk.* The per-patient cap is `max_sentences = 2,048` units. The featurizer and the
       rich-records cache count each patient's kept and total units (`chunk_retention_summary`)
       and fail closed (`ValueError`) unless 90% of the patients of a cohort, or of a cache split,
       keep at least `min_chunk_retention = 0.95` of their units (the summary's `p10` is the
       retention that 90% of patients reach, an order statistic). SentKM's MaxSim runs
       in blocks of 131,072 unit occurrences and NumKM gathers its anchors in blocks, so memory
       grows linearly with the units kept.
     - *Note types.* `note_type_vocab = "contract_2026-12-11"` types every note with the 15-type
       vocabulary of `oci/longitudinal/note_types.py`: the contract's note types, with telephone
       and portal contacts and pathology, imaging, and molecular reports kept apart, plus
       unclassified clinic notes. The type comes from the note's title line (`rich_records`: an
       upper-case title such as `TELEPHONE ENCOUNTER`; `heldout_bench`: `[Day N] Title`) or, in
       MMAI v23, from its `event_type` (an event type that is not a v23 type but names a
       canonical type gives that type, and any other falls back to the title). Notes with empty
       text count in no timeline column.
     - *Day markers.* A leading `[Day N]` marker (the `heldout_bench` note header) is removed
       from every note's text before any text feature reads it (`strip_day_markers`, which only
       this preset sets; `note_types.strip_note_day_markers`): the training corpora carry the day
       in `day_from_index` only, and the marker would otherwise enter NumKM, the note stream's
       numeric mentions, and the clinical TF-IDF as a measurement of `-N`. The 16 note-timeline columns become 38 (8 generic, then a
       log count and a share per type), all from day differences, so the timeline-and-cadence
       block has 48 columns. The `heldout_bench` titles are copies (`oci` never imports
       `heldout_bench`), checked against `heldout_bench.scaffold` by `tests/test_heldout_bench.py`;
       the `rich_records` titles are checked against `synthetic_data.rich_records.compose` by
       `tests/test_rich_stream_c.py`.
     - *Chunk stream.* `note_chunk_stream = True` adds every kept chunk's embedding, with its note,
       to the note stream, which the learned within-note pooling of Stage 3 reads.
     - *Evaluation.* The prior rounds' explicit-feature methods (`oci.rounds.methods.ROUND_FEATURE_PRESET`)
       use this preset on the `heldout_bench` records, and a `MultimodalTabularPFN` checkpoint is
       always featurized with its own training preset. The sealed adapters apply the same
       retention check to every cohort (context and query patients) and write each cohort's
       retention beside its predictions (`docs/pfn_evaluation.md`).

     On a fake-writer `rich_records_v1` corpus (120 patients; 343 units per patient at the
     median, 644 at the 90th percentile, 1,459 at most), a cap of 320 keeps 50% of the units of
     the patient at the 10th percentile of retention (68 of 120 patients truncated), 512 keeps
     80%, 1,024 keeps all of them (2 patients truncated), and 2,048 keeps every unit.
   - **Additional presets (`EXPLICIT_FEATURE_PRESETS`):** `sent_256` (`476`), `struct_only` (`220`),
     `sent_256_lex_128` (`604`), `explicit_temp128` (`693`), `explicit_full` (`1,077`),
     `sent_256_num_128_tfidf_192`, `multimodal_presence_chunks64_2026-12-10` (the columns of
     `multimodal_presence_2026-12-09`, from 64-token note chunks), and
     `multimodal_presence_chunks64_rich_2026-12-11` (long records, above).
   - **Production benchmark suite:** `scripts/eval_multimodal_suite.py` /
     `scripts/run_multimodal_eval_h200.sh` evaluates real OCI Stage-2 catalogs, Full-LLM
     realistic cohorts, complex out-of-family Full-LLM cohorts, and complex tabular
     `S7`–`S12b` stress cohorts head-to-head against one or more `MultimodalTabularPFN`
     checkpoints via `--multimodal-run-dir` (repeatable). Each preset and checkpoint gets the
     cohort encoding its reference adapter builds (`explicit_feature_needs`: note timeline and
     cadence columns, read with `note_timeline_day_from_index` where the config says so);
     presets and checkpoints whose text units or note-timeline variants differ get separate
     encodings, and assembly refuses an encoding that lacks the timeline/cadence columns a config
     needs. Role summaries average each model's per-fold role reports over its own outer folds
     (`feature (k/n)`, a feature absent from a fold counting as 0 there).

2. **Stage-3 Multimodal Foundation Pre-Training (`MultimodalTabularPFN`):**
   `MultimodalTabularPFN` is a self-contained Stage-3 synthetic foundation-model pre-training
   pipeline (distinct from single-dataset adaptation in `oci/longitudinal/adapt.py`) producing
   a general zero-shot multimodal checkpoint:
   - Keeps Stage-1 `TinyOncBERT` permanently frozen in `eval()` mode.
   - Keeps all explicit multimodal columns unmixed and appends `32` trainable temporal/numeric
     columns `Z` produced by `StructuredTemporalEncoder`: five `EventTransformer`s (`labs`,
     `vitals`, `encounters`, `pros`, and chronological notes enriched with HTR's zero-initialized
     `ChunkNumberSummary` + residual embedding adapters `--enable-text-adapter`), with per-modality
     presence/burstiness/cadence stats fed into each `_SummaryProjector`, 16-d cross-modal presence
     concatenated before `out_proj` (`--enable-presence-features`), and a true 4-d cross-modal
     inter-event clock (`--cross-modal-clock-dim 4` in `CrossModalTimeline`).
   - Initializes from Stage-2 `SparseTabularCausalPFN_2026-12-09` (`checkpoint.pt` final) and
     trains in two self-contained phases over `1,500` steps (`grad_accum_steps = 8`):
     - **Phase 3a (steps `1..250`, frozen-head annealed warmup):** Holds `tabular_head` frozen
       (`--tabular-freeze-steps 250`, `tabular_lr = 0.0`, `0%` tabular replay) while waking up
       the from-scratch 5-modality encoder via annealed `aux_z_loss` (`0.35 → 0.0`) and smooth
       affine ARD gate floor (`0.20 → 0.0`). The trainer backpropagates first through
       the full prediction head and then through the learned-column-only head. It adds
       their gradients at the temporal columns and backpropagates once through the
       encoder. The profiler measures this connected warmup step on synthetic charts,
       including notes with unusually many measurements.
     - **Phase 3b (steps `251..1500`, selective gentle head co-adaptation):** Gently unfreezes
       `tabular_head` (`--tabular-lr 2e-5`, L2-SP `--anchor-weight 2e-4`) on a 3-way mixture
       (`50%` 8-family tabular replay / `25%` Stream-A `mmai/v23` / `25%` Stream-B informative-presence
       longitudinal simulator across all **31 non-empty modality subsets** of `{notes, labs, vitals,
       encounters, pros}` including PROs-only, labs-only, no-PROs, and notes-only, with nonlinear
       and interacting burst/dropout/collider equations), detaching `tabular_head` on noisy
       `notes_only` micro-steps (`--detach-head-on-notes-only`). Stream-B training episodes seed
       their patients with even seeds; monitoring episodes (`sample_informative_presence_episode(...,
       held_out=True)`) draw odd patient seeds from `np.random.SeedSequence`, following the
       even-training/odd-evaluation rule of `oci/evaluation/tiers.py`.
   - **Stream-A `mmai/v23` cache (`artifacts/mmai_v23_multimodal_cache`, `oci/longitudinal/mmai_v23.py`):**
     Strictly patient-disjoint from `TinyOncBERT`'s `notes_read = 564,224` cutoff (`37,421`
     `train_unseen` / `8,422` `validation` / `8,296` reserved `test` patients), using
     `--v23-unmeasured-conf-sign independent`, MCAR + access-collider note thinning
     (`--v23-note-presence-prob 0.35`), and 26-d note timeline + cadence features
     (`--v23-include-note-cadence`). Any `--v23-note-presence-prob > 0` thins notes in 40% of
     Stream-A episodes, requires `--v23-include-note-cadence`, and requires a cache in format 3
     (`CACHE_FORMAT_VERSION = 3`), whose per-note provenance sidecars
     (`sent_note_local.int16.npy`: each cached sentence's note; `note_timeline_parts.int32.npy`:
     each note's event type, word count, and ISO date) let a thinned episode rebuild every
     note-derived channel from the retained notes: the note stream, cadence, `SentKM` over the
     retained notes' sentences, `NumKM` over their numeric mentions (note positions recomputed),
     and all 16 timeline columns. These match a record holding only the retained notes, up to the
     per-patient 320-unit cap applied when the cache was built. The cache keeps lexical counts per
     patient, not per note, so thinned episodes omit the lexical SVD and TF-IDF columns. Training
     and `sample_episode` refuse thinning on an older cache; rebuild it with
     `./scripts/prepare_mmai_v23_cache_h200.sh`. The Stage-3 resume check covers
     `v23_include_note_cadence` and `v23_note_presence_prob`.
   - **Chunked cache (`artifacts/mmai_v23_multimodal_cache_chunks64`):** `python -m oci.longitudinal.mmai_v23 prepare
     --note-chunk-tokens 64` (`NOTE_CHUNK_TOKENS=64` for the H200 script) builds the cache from
     64-token note chunks, encoded without truncation; its `manifest.json` records
     `note_chunk_tokens` and `sent_max_length`. Every note needs a day: `--undated-note-days`
     (default `error`) stops the build at a patient with a note without a usable day, and
     `synthetic_spacing` gives such notes the 30-day fill; the manifest records the policy
     (`undated_note_days`). Stage 3 checks that the training and validation
     caches were built with its feature preset's `note_chunk_tokens` and stops otherwise
     (`check_v23_cache_note_units`); a cache without the field counts as clause units.
     `MultimodalTabularPFN_programs_round01` and the archived
     `MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10` read this cache. With the
     long-record preset, Stream-A episodes carry the chunk stream and the 15-type note timeline
     (MMAI v23 event types mapped to the canonical types), from the cache's per-note provenance;
     the cache keeps its 320-unit cap.
   - **Learned within-note pooling and note types (`--note-chunk-pooling`,
     `--note-type-embedding`; both need the note stream and default off).** With the chunk
     stream, each note's input to the note `EventTransformer` is an attention pool of its chunk
     embeddings (a linear score per chunk, softmax within the note, then L2 normalization)
     instead of the cached mean; `--note-type-embedding` adds a learned embedding of the note's
     canonical type (one extra row for unknown types). Both modules are zero-initialized and
     created after every legacy module, so the pool starts as the mean, the type embedding as
     zero, and every other initial weight is unchanged; a warm start from an encoder without them
     (`--structured-init-dir`, `--init-from`) keeps them at zero. Checkpoints record both settings
     only when they are on.
   - **Stream-A note-day shift (`--v23-note-day-shift`, default off).** The MMAI v23 cache dates
     every patient's last note at day 0, while evaluation records end before their index date.
     With the shift, each Stream-A patient's notes move back by a last-note-to-index gap drawn
     from the rich cache's training split (its own random stream, `[seed, 6007]`), and every
     day-derived note channel (note stream times, timeline, and cadence) is rebuilt from the
     shifted days. It needs both caches.
   - **Stream C: rich-records episodes (`--rich-cache-dir`, `--rich-prob P`, default 0).** A
     fraction `P` of micro-steps are episodes from a cache of a `rich_records_v1` corpus
     (`oci/longitudinal/rich_cache.py`, built by `python -m oci.longitudinal.rich_cache prepare`,
     below), run in the main process like Stream A:
     - *Cache:* `prepare` encodes the corpus once under a feature preset (default
       `multimodal_presence_chunks64_rich_2026-12-11`) into memory-mapped arrays with per-note
       provenance: each kept chunk's embedding and note, mean-pooled note embeddings with their
       days and timeline parts, `[MASK]`-anchored numeric mentions with their note, each note's
       clinical 1-2gram counts over the split's vocabulary (1-2grams of at least two patients,
       at most 50,000), the structured summary and presence vectors with each patient's
       structured event days and encounter settings, each patient's structured events (labs,
       vitals, PROs, encounters) as canonical JSON, a 64-bit key of each chunk's text and of each
       mention's `[MASK]` anchor, the documented table, each patient's kept and total units, the
       last-note-to-index gaps, and the backbone's SHA-256 (format `rich_records_cache_v2`;
       loading a cache of another format fails with the rebuild command). A tenth of the
       cohorts, chosen by a hash of the question ID (`--monitor-fraction`), or the cohorts named
       by `--monitor-cohorts` form the `monitor` split and the rest `train`. Use
       `--resume` from the start to checkpoint each cohort and continue a matching partial
       build. A fresh build requires an empty output directory. `--vocabulary-file` loads
       split vocabularies from `oci.longitudinal.rich_cache_vocab`. `--staged-corpus` reads a
       local copy after checking the manifest and the hashes of observed files. If a split
       misses the retention floor, the builder writes `retention_failed.json` and withholds
       `manifest.json`. It never opens the corpus's `oracle/` directory or reads a column
       named like latent truth (`true_*`, `oracle_*`, `ground_truth*`, `latent*`).
     - *Patients:* a log-uniform context size in `--rich-min-context`..`--rich-max-context`
       (defaults 120 and 4,000) with `--rich-query-size` (128) query patients, from one cohort
       or one cancer (each half the time) with probability `--rich-within-cohort-prob`
       (default 0.65), else from the whole split. Among pools large enough for the study,
       selection weights are proportional to the inverse square root of pool size, capped
       at four times the smallest weight. If no pool of the chosen type fits, sample the
       whole split. Split-wide studies allocate equal quotas across cohorts, redistribute
       shortages and shuffle patients before dividing context and query rows. Only the
       split size can shorten a study. The query count is at most a fifth of the episode.
     - *Treatment and outcome* come from the prior library, which Stream C requires
       (`--prior-library`): a grammar or named program bound to the episode's documented
       columns (the contract's 70 columns, plus the cohort's 8 disease-feature columns when the
       episode holds one cohort; `causal_programs.binding.bind_to_records` with each column's
       contract type, columns seen in under 10% of patients left out, up to 8 draws), or, in a
       fraction `stream_c.record_program_prob` of episodes, one of the library's
       `stream_c.record_programs`, which read the documented columns by name
       (`causal_programs.simulate_on_records`). Only record programs whose every column is
       bindable in the episode (observed in at least 10% of its patients and not constant) are
       drawn, by their renormalized weights; when none is, the episode takes a bound tabular
       program instead (`record_unreadable`). Training refuses a library whose record programs
       read a column the cache does not document. Legacy macros are never drawn
       (`sample_library_program`, as in Stream B), and an episode in which no program binds
       within the 8 draws is skipped (`rich_skipped` in `metrics.jsonl`). The library choice
       uses its own random stream (`[seed, 4513]`).
     - *Note thinning* (`--rich-note-presence-prob P`, 0.35 in the preset): a fraction `P` of
       episodes thin notes, 3/8 of them MCAR and 5/8 by an access collider of severity and SES
       barriers; every note channel (note stream, chunk stream, SentKM, NumKM with recomputed
       note positions, TF-IDF over the retained notes' per-note 1-2gram counts, the timeline and
       cadence, and the note-dependent parts of the structured summary and presence vectors) is
       rebuilt from the retained notes, and the documented columns computed from note metadata
       neither enter the episode's mechanism nor are revealed.
     - *SentKM and NumKM* are fitted as the live featurizer fits them: each distinct context
       chunk text once (by its key), and each distinct context `[MASK]` anchor once with a
       `log1p(count)` weight, so boilerplate and copied sections repeated across notes do not
       fill the centroid pool. The MaxSim and NumKM projections read every unit.
     - The `MultimodalTabularPFN` preset samples four equally likely views.
       `notes_only` provides the note stream. `longitudinal` adds structured events,
       summaries and presence features. `documented` combines the notes with a table
       of extracted variables. `longitudinal_documented` includes all three.
       The table draws a 30–70% share of active program columns, rounded to at
       least one when available, plus 5 to 39 other columns when available.
       Half of the tables receive up to 30% random missingness per column.
       `--detach-head-on-notes-only` freezes the tabular head on notes-only examples.
     - The preset applies [partial capture](design_notes/stream_c_documentation.md#training)
       after drawing the mechanism in 15% of studies in each view except `documented`.
       In `longitudinal_documented`, the table is reconstructed from the retained
       chart. Unrecoverable values are masked, and columns missing throughout the
       context receive no role hints. The reference monitor omits partial capture.
     - *Monitoring* (`--rich-eval-split`, default `monitor`; `--rich-eval-studies`,
       `--rich-eval-context`) uses the `rich_records` selection seeds of
       `benchmarks/pfn_tiers.json` (at most its `max_studies`, 256) and logs CATE RMSE, the
       zero and arm-mean baselines, within- and pooled correlation, propensity and ATE error,
       the mean context size, and the same by observation mode. The monitors run when any of
       them has studies; without the longitudinal monitor (`--eval-studies 0`), checkpoint
       selection uses Stream A's monitor, else Stream C's.
     - Stage 3 checks that the cache was built with the run's feature preset (note units, cap,
       note-type vocabulary) and backbone, and with `P > 0` that `v23_prob + rich_prob +
       multimodal_prob` is at most 1 (tabular replay takes the rest). Settings record the
       cache's `manifest.json` SHA-256, and resume refuses a changed `rich_prob`, cache, or
       day-shift setting. With `P = 0` and the shift off, the micro-step schedule and every
       episode are the same as without the options.
   - **No checkpoint selection (`--no-select-best-checkpoint`):** Periodic in-domain evaluations
     log diagnostics only; the final `checkpoint.pt` at step `1,500` is evaluated directly,
     matching `SparseTabularCausalPFN_2026-12-09`.

```bash
# --- Production 3-Stage MultimodalTabularPFN (2026-12-09) ---
# Note cache (format 3; rebuilds in place, needed once for Stream-A note thinning):
./scripts/prepare_mmai_v23_cache_h200.sh

# Chunked note cache for the prior rounds' Stage 3 (64-token clause-aware chunks):
NOTE_CHUNK_TOKENS=64 OUTPUT_DIR=artifacts/mmai_v23_multimodal_cache_chunks64 \
  ./scripts/prepare_mmai_v23_cache_h200.sh

# Stream-C cache of a rich_records_v1 corpus (new, empty output directory; one GPU):
python -m oci.longitudinal.rich_cache prepare --corpus RICH_CORPUS \
  --output-dir artifacts/rich_records_cache_chunks64_2026-12-11 --device cuda
python -m oci.longitudinal.rich_cache report --cache-dir artifacts/rich_records_cache_chunks64_2026-12-11

# Stage 3 training (from-scratch 5-modality presence-aware 4-d clock encoder + Phase-3b co-adaptation):
./scripts/train_multimodal_tabular_pfn_2026-12-09.sh

# Full development multimodal & tabular benchmark suite
./scripts/run_multimodal_eval_h200.sh

# Optional: refresh mmai/v23 factor vocabulary/matrices in-place on CPU without re-embedding notes
python -m oci.longitudinal.mmai_v23 rebuild-factors \
  --cache-dir artifacts/mmai_v23_multimodal_cache \
  --extraction-source /ksg/kehl_mm_data/mmai-clinical-extraction-v4

# Zero-shot evaluation on held-out MMAI v23 validation split (keeping --split test strictly reserved)
python -m oci.longitudinal.mmai_v23 evaluate \
  --cache-dir artifacts/mmai_v23_multimodal_cache --split validation \
  --tabular-run-dir artifacts/SparseTabularCausalPFN_2026-12-09 \
  --multimodal-run-dir artifacts/MultimodalTabularPFN_2026-12-09 --device cuda
```

`mmai_v23 evaluate` refuses a cache whose text units differ from a `--multimodal-run-dir`
checkpoint's feature preset (`note_chunk_tokens`) and gives the episodes the checkpoint's chunk
stream and note-type vocabulary, as training's Stream-A monitor does (the note-day shift needs
a rich cache and is not applied).

Evaluation seeds come from the tier registry (`benchmarks/pfn_tiers.json`):
without `--seed`, `mmai_v23 evaluate` uses the `validation_final` seed and
`multimodal_pfn evaluate` the `validation_final` seed and the validation part of
the Nemotron held-out designs. Training-time monitoring uses the `selection`
seeds and designs. Each evaluation JSON adds a `harness` block scored by
`oci/evaluation/cate_metrics.py` with an arm-mean baseline. See
[Evaluating the causal foundation models](pfn_evaluation.md).

`multimodal_pfn train --preset NAME` takes every training setting from
`oci/longitudinal/multimodal_pfn_presets.py`. Explicit flags override the
preset, and the run directory's `train_args.json` records them with the code
hashes. A run started from a preset resumes only with that preset and the same
settings; the device and worker counts may change. Like the tabular trainer,
training first turns off PyTorch's cuDNN attention backend
([tabular PFN training](tabular_pfn.md)). Five presets are available.

| Preset | Recipe |
|---|---|
| `MultimodalTabularPFN` | Mixed binary, continuous and RMST training initialized from `artifacts/SparseTabularCausalPFN`. Stream B includes structured covariates with probability 0.60. Stream C uses `artifacts/rich_records_cache_mixed_rmst` and includes longitudinal records with documented covariates. |
| `MultimodalTabularPFN_programs_round01` | Round 1 of the prior rounds on long records (run by `scripts/train_programs_round.sh`): the `MultimodalTabularPFN_2026-12-09` recipe initialized from `artifacts/prior_rounds/round_01/SparseTabularCausalPFN_programs_round01` (`final`), with `prior_library=benchmarks/prior_rounds/library/round_01.json` and `stream_b_library_prob=0.5`; the `multimodal_presence_chunks64_rich_2026-12-11` feature preset with `note_chunk_pooling` and `note_type_embedding`; Stream C from `artifacts/rich_records_cache_chunks64_2026-12-11` (`rich_prob=0.25`, splits `train` and `monitor`, contexts 120–20,000 with 128 queries, note thinning 0.35, observation modes 0.40/0.40/0.20, within-cohort 0.65, monitor 32 studies at 800); Stream A from `artifacts/mmai_v23_multimodal_cache_chunks64` (`v23_prob=0.125`, contexts 120–20,000) with `v23_note_day_shift`; Stream B at `multimodal_prob=0.25` (contexts 100–5,000, `simulated_max_context`); tabular replay with contexts 80–20,000. Note streams stay on the host (`host_note_stream`), every context patient's encoding gets gradients (`encoder_grad_patients` unset), and a 4-study monitor runs at 20,000 patients (`eval_large_context_size`, `eval_large_studies`) beside the 5,000-patient Stream-B monitor. Of the 8 micro-steps of a step, 1 is Stream A, 2 Stream C, 2 Stream B, and 3 tabular replay (during the frozen-head phase: 2, 3, 3, and none) |
| `MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10` | The earlier round-1 recipe: the same initialization, library, and `stream_b_library_prob`, the `multimodal_presence_chunks64_2026-12-10` feature preset (64-token chunks under the 320-unit cap), and the chunked cache `artifacts/mmai_v23_multimodal_cache_chunks64`, without the rich corpus |
| `MultimodalTabularPFN_2026-12-09` | Production recipe ([pre-registration Part A4](design_notes/pfn_sealed_preregistration_2026-12-09.md); `scripts/train_multimodal_tabular_pfn_2026-12-09.sh`): initialized from `SparseTabularCausalPFN_2026-12-09` (`final`), `multimodal_presence_2026-12-09`, `enable_presence_features=True`, `cross_modal_clock_dim=4`, exhaustive 31-subset informative-presence Stream B, Stream-A independent-sign confounding + note thinning/cadence, `select_best_checkpoint=False` |
| `MultimodalTabularPFN_2026-12-03` | Archived 2026-12-03 recipe (3-d clock, no explicit presence block, initialized from archived `SparseTabularCausalPFN_2026-11-29`) |

**Large contexts.** These `multimodal_pfn train` options (all off by default, so earlier
recipes and runs are unchanged) let Stage 3 train on contexts of up to 20,000 patients:

- `--host-note-stream` builds the Stream-A and Stream-C note streams in host memory.
  Both keep mention embeddings in the cached float16 format. The temporal encoder moves each
  `temporal_chunk_size` block of patients to the device when it encodes it, inside the
  checkpointed closure in training, so the recompute moves the block again and only the block
  in use is on the device. The values equal those of a device-resident stream.
- `--encoder-grad-patients K`: in a training pass with more than `K` context patients, the
  temporal encoder encodes a seeded random set of context blocks covering at least `K`
  patients with gradients and the other context blocks without; query patients always get
  gradients. Context and query patients then fall in separate blocks. The block choice is
  drawn from the run seed, the step, and the micro-step. Every patient's learned columns still
  enter the head. This saves time, not memory: with checkpointed blocks the encoder's peak is
  one block whatever the context size. On an H200 NVL (`scripts/profile_pfn_context_scaling.py`,
  rich-record density) a 20,000-patient pass peaked near 90 GiB (the head's), and full gradients
  took 35–38 s per 20,000-patient episode against 23 s with `K = 5,000`, about 20% more over a
  run, so the round-1 preset leaves it unset.
- `--simulated-max-context N` caps Stream-B contexts at `min(--context-size, N)` (Stream B
  encodes its text with the backbone in every episode).
- `--eval-large-context-size N --eval-large-studies S` adds a monitor at a context of `N`
  patients on Stream C's `--rich-eval-split` (else on Stream A's `--v23-eval-split`), capped by
  the split's size, logged in `metrics.jsonl` as `eval_large_*` (`source`, `context_size`,
  `mean_n_ctx`, `studies`, CATE, zero-CATE, propensity, and ATE errors, within-study and
  pooled correlations). Its seeds occupy a separate range in the source's selection
  tier. The log includes the seed base and distinguishes requested size from mean
  actual context size.

Checkpoint settings record these options only when they differ from their defaults.

The sealed adapter (`oci/evaluation/sealed_fm_methods.py`) keeps its per-patient TinyOncBERT
encodings in host memory (`PatientEncodingCache`). It merges a cohort there and
projects tables with more than 131,072 distinct embeddings in blocks. The temporal
encoder transfers one block of histories at a time. Numeric values use a signed
log transform. Relative day markers are excluded from numeric mentions.

With multiple GPUs the trainer assigns the most expensive studies first to the
rank with the least estimated work. Context length and stream determine the cost
estimate. The original micro-step index determines each study's random draws.

**Training with the shared study generator.** The `MultimodalTabularPFN` preset uses
the [unified prior](unified_prior.md) on eligible inputs from each of the three
streams and tabular replay. All Stream B studies use the informative presence
stream and shared mechanism sampler. To transfer a learned tabular distribution
use `--prior-library` with a frozen copy of `teaching/trained_prior.json`.
The tabular policy stays fixed during multimodal training.

**Historical program-library replay.** These `multimodal_pfn train` options connect Stage 3
to a prior round's program library ([prior rounds](prior_rounds.md)):

- `--prior-library PATH` gives tabular replay and the in-loop tabular monitor a `PriorConfig`
  with that `library_path` (without the flag, the prior saved in the tabular checkpoint is used,
  library included). Workers load the library once per process and check its SHA-256, which
  the checkpoint settings and `train_args.json` record; resume refuses a library whose bytes
  changed.
- `--stream-b-library-prob P` (default 0) is the share of Stream-B episodes whose mechanism
  comes from the library. Such an episode draws a grammar or named program
  (`sample_library_program`) and binds it to the columns of the episode's records that its modalities identify
  (`causal_programs.binding.bind_to_records`: each column the mechanism reads maps to a distinct
  record column of a compatible type, binary to binary and continuous, count, or ordinal among
  themselves; columns seen in under 10% of patients are left out, and missing values stay
  missing for the program's missingness reads). Treatment, outcome, and the true effects then
  come from `causal_programs.simulate_on_records`. A program that cannot be bound is redrawn up
  to 8 times before the episode falls back to the built-in equations. Episode provenance
  records `mechanism_source` (`builtin` or `library`), `program_sha256`,
  `bound_program_sha256`, `program_columns`, `library_attempts`, and `library_fallback`. The
  library-or-built-in choice uses its own random stream, so built-in episodes are identical
  with or without a library, and the Stream-B monitor keeps the built-in equations so it stays
  comparable across rounds.
- Stream C (above) draws every mechanism from the same library: its grammar and named programs,
  bound to the documented columns, and its `stream_c.record_programs`
  ([tabular PFN](tabular_pfn.md)).
- `--init-from RUN_DIR_OR_CHECKPOINT` warm-starts every weight (temporal encoder, presence
  block, and tabular head) from an earlier Stage-3 checkpoint with a fresh optimizer and the new
  run's settings; the L2-SP anchor is the source head. The head's configuration and prior come
  from `--tabular-init-dir` when it is given (its weights are not used), otherwise from the
  source. Shape mismatches (listed), a different backbone, a temporal encoder on only one side,
  and combination with `--structured-init-dir` are refused; the source SHA-256 is recorded and
  a resumed run must name the same source. `--init-from-head tabular_init_dir` (with both flags)
  instead takes the tabular head's weights and its L2-SP anchor from `--tabular-init-dir` (a new
  round's Stage-2 model) and only the temporal encoder from `--init-from` (the previous round's
  Stage-3 model); the default `source` keeps every weight from `--init-from`.

When the tabular head has `small_p_fixes` ([tabular PFN](tabular_pfn.md)), Stage 3's
conditioning applies the same small-P computations through the shared tabular helpers, so the
head sees the features it was trained on; with the setting off it is unchanged.
`scripts/train_programs_round.sh` runs a round's tabular and Stage-3 training (`ROUND`,
`STAGE=tabular|multimodal|both`, `TABULAR_INIT_FROM`, `MM_INIT_FROM`, `MM_INIT_HEAD`, `MM_PRESET`,
`TABULAR_STEPS`, `MM_STEPS`, `LIBRARY`, `DEVICE`, `NUM_WORKERS`; with `MM_INIT_FROM` it passes
`--init-from-head ${MM_INIT_HEAD:-tabular_init_dir}`, so a warm-started round's Stage 3 combines
the round's new tabular head with the previous round's temporal encoder): it refuses a dirty tree, resumes when a
checkpoint exists, uses the round-01 presets with explicit overrides for later rounds, and
stops with the rebuild command when Stage 3 needs a format-3 `mmai_v23` cache that is missing.
Before Stage 2 starts it also checks the Stream-C cache of a preset with `rich_cache_dir` (here
`artifacts/rich_records_cache_chunks64_2026-12-11`): a missing cache, a missing training split, or
one built with other note units, cap, retention floor, or backbone stops it with the `rich_cache
prepare` command. `MM_PRESET` picks another Stage-3 preset for a new run (for example the archived
`MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10`, which needs no rich cache; presets
named `MultimodalTabularPFN_programs_roundNN*` get no library or tabular-run overrides); a resumed
run keeps its recorded preset and refuses a different `MM_PRESET`.
