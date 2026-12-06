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

Five modality-specific transformers summarize the five event streams using a learned
clock embedding of `log1p(-day_from_index)`, `log1p(elapsed_days)`, and a first-event
indicator (accepting events on or before the index day, `day_from_index <= 0`, with
`delta_years` optional for real EHR tables). Clinical notes combine their temporal
`EventTransformer` slots with cross-note max-pooled attention and token representations so
findings documented at an earlier visit are never diluted across a long chart; passing
`--per-slot-note-temporal` upgrades this residual to preserve per-slot longitudinal
progression (`max`, `latest`, `latest - first` delta, and learned timestamp-conditioned
attention across visits) independently for every note concept slot. Labs, vitals, PROs,
and encounters each pair their `EventTransformer` summary with an explicit per-stream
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
day (`day_from_index <= 0`), and `delta_years` is optional. Context also requires
`treatment_indicator` and `outcome_indicator`. Patient IDs must be unique within each
file and disjoint across files; context and query files may use different Arrow ID
types. Output columns are `patient_id`, `risk_control`, `risk_treated`,
`risk_difference`, `risk_control_sd`, `risk_treated_sd`, `propensity_score`, and
`outside_overlap`. If either arm has fewer than five context patients, `predict` warns
on `stderr`.

## Multimodal Tabular Composition (Option A) and Continued Multimodal Pre-Training (Option B / v6–v7)

In addition to end-to-end `CausalStudyModel` training, `oci/longitudinal/option_b.py`
provides two **zero-shot** multimodal causal foundation-model architectures built on top of
frozen `TinyOncBERT` (`artifacts/tinyoncbert_6l_384d`) and `SparseTabularCausalPFN`
(`oci.tabular_pfn`):

1. **Option A — Zero-Shot Composition (`extract_option_a_features`):**
   Converts each study's longitudinal records strictly on context rows into an unmixed
   tabular matrix and runs a single zero-shot forward pass of a frozen tabular PFN
   (v4 or v5) with zero multimodal training.
   - **Default lean preset (`sent_256`, `476` cols):** `220`-d `patient_summary_vector` +
     `256`-d context-fitted frozen `TinyOncBERT` spherical k-means sentence MaxSim.
     Empirically outperformed wider collinear tables zero-shot on Full-LLM cohorts at
     `N_ctx = 800`.
   - **Optional ablations (`OPTION_A_PRESETS`):** `struct_only` (`220`), `sent_256_lex_128`
     (`604`), `option_a_temp128` (`693`), and `option_a_full` (`1,077` = `220` summary +
     `153` NaN-preserving nadir/peak/delta + `64` ICD/CPT SVD + `256` all-note SentKM +
     `256` latest-note SentKM + `128` LexSVD).
   - **Production benchmark suite:** `scripts/eval_multimodal_suite.py` /
     `scripts/run_multimodal_eval_h200.sh` evaluates real OCI Stage-2 catalogs, Full-LLM
     realistic cohorts, complex out-of-family Full-LLM cohorts, and complex tabular
     `S7`–`S12b` stress cohorts head-to-head against Run 5 and one or more Option B
     checkpoints via `--option-b-run-dir` (repeatable).

2. **Option B (`v6 / v7`) — Continued Multimodal Pre-Training for Zero-Shot Use (`MultimodalTabularPFN`):**
   Option B is **not** per-dataset applied fitting (compare `oci/longitudinal/adapt.py`
   for single-dataset factual adaptation); it is a second phase of **synthetic foundation-model
   pre-training** that produces a general zero-shot multimodal checkpoint:
   - Keeps `TinyOncBERT` permanently frozen in `eval()` mode (preserving Full-LLM prose
     generalization and avoiding 10× BERT backprop overhead).
   - Keeps all explicit Option-A columns unmixed and appends `24` trainable temporal columns
     produced by a lightweight `StructuredTemporalEncoder` (4 structured stream
     `EventTransformer`s + `CrossModalTimeline` over `labs`, `vitals`, `encounters`, `pros`,
     warm-started from all 203 structured tensors of Run 5 `best_checkpoint.pt`).
   - Warm-starts a `SparseTabularCausalPFN` head (`v4` or `v5`) and trains jointly via an
     exact differentiable hybrid forward pass (preserving `NaN` handling on explicit columns
     with zero `NaN` grads while backpropagating cleanly through the ARD LOO-CV ridge solvers
     and residual Two-Way TabPFN into `StructuredTemporalEncoder`).
   - Supports **2-way (`v6`)** or **3-way (`v7`) mixed synthetic episode streams** with
     differential LRs (`temporal_lr=2e-4`, `tabular_lr=3e-5`) and proximal L2-SP anchor
     regularization (`1e-4`) toward the initial tabular checkpoint:
     - **Long-note pan-cancer MMAI v23 (`oci/longitudinal/mmai_v23.py`, optional 35% in `v7`):**
       Enforces exact patient-disjointness from `TinyOncBERT`'s curated note cutoff
       (`notes_read = 564,224` in `artifacts/tinyoncbert_6l_384d/work/curated/manifest.json`),
       isolating the `37,631` `v23` `train` patients never read by `TinyOncBERT`
       (`37,421` with ≥1 non-empty sentence in `train_unseen`, ~53% of `v23` `train`) while
       keeping `validation` (`8,422` cached / `8,470` total) and `test` (`8,296` cached /
       `8,340` total) strictly reserved for zero-shot evaluation. Uses balanced round-robin
       head/tail multi-note sentence extraction (`note_sentences_balanced`, cap `320` clauses
       across all ~14 notes/patient) pre-embedded once into a memory-mapped fp16 cache
       (`artifacts/mmai_v23_option_b_cache`), paired with `579` train-only clinical covariates
       extracted from `mmai-clinical-extraction-v4` (`250` positive biomarkers, `100`
       tested-negative biomarkers, `100` drug agents, plus `129` TNM/staging, sites,
       histologies, alteration classes, settings, responses, discontinuation reasons,
       toxicities, metastatic sites, clinical events, procedures, and note-parsed demographics;
       refreshable in-place on CPU in ~7.5 min via
       `python -m oci.longitudinal.mmai_v23 rebuild-factors`) and GPU chunked context-only
       SentKM MaxSim (`< 50 MB` VRAM) re-equated on the fly across single-cancer (65%) and
       pan-cancer (35%) cohorts in notes-only (55%) and hybrid structured+long-note (45%) modes
       across 4 causal DGP regimes (`sparse_clinical`, `null_hte`, `epistatic_subgroup`,
       `dense_nonlinear`).
     - **5-stream longitudinal simulator (`nemotron_5000.json.gz` `split == "train"` +
       `nemotron_5000_paraphrases.json.gz`; 50% in `v6`, 25% in `v7`):** outcome, CATE, and
       propensity losses across labs, vitals, encounters, PROs, and notes.
     - **Pure-tabular replay (`oci.tabular_pfn.prior.sample_tabular_study`; 50% in `v6`, 40%
       in `v7`):** matches the initial tabular checkpoint's exact `PriorConfig` with full
       6-class role and screener supervision to prevent tabular forgetting.
   - **Validation selection & host-RAM hardening (`v7`):** Executes `v23` episode generation
     directly in the main process (reading only fp16 memmaps, zero worker duplication), caps
     worker arena fragmentation (`MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false
     NUM_WORKERS=3`), evaluates both `nemotron_5000` held-out and `mmai/v23` `validation`
     every 100 steps, and selects `best_checkpoint.pt` by the 50/50 composite
     `selection_cate_rmse = 0.5 * (long_cate_rmse + v23_cate_rmse)`.
   - **End-to-End Text + Numeric Pipeline (`v8`, `oci/longitudinal/note_numbers.py` +
     `oci/models/htr_number_summary.py`):** Solves `SentKM`'s blindness to continuous numerical
     magnitudes in raw clinical prose (`age`, `NLR`, `creatinine clearance`, labs, vitals, tumor
     dimensions) by combining **two complementary numeric channels** with context-only lexical SVD:
     1. **Channel A — Study-Adaptive `[MASK]`-Anchored `NumKM` (`num_km_k = 128`, `tau = 0.70`,
        explicit continuous columns):** Reuses HTR's `HTR_NUMBER_PATTERN` to detect numeric
        measurements while skipping clinical identifiers (`R05.9`, `T2N0`, `BRCA1`), dates,
        hyphenated specimen IDs, and list bullets; replaces each number span with whitespace-padded
        `[MASK]` so frozen `TinyOncBERT` emits value-invariant contextual anchor states (grouping
        `age 52` and `age 81` into one concept and deduplicating masked templates across patients).
        Strictly context-only GPU spherical k-means routes mentions to their best centroid (`>= tau`)
        and populates exact latest-in-timeline `float32` scalar values with genuine `NaN`
        missingness plus context-only outlier winsorization and heavy-tail `log1p` — giving
        `SparseTabularCausalPFN` true continuous numeric columns for its `[X, X^2, tanh(1.5 X),
        M_c]` ARD and pairwise interaction solver.
     2. **Channel B — Trainable 5-Stream `NoteNumberTemporalEncoder` reusing HTR
        `ChunkNumberSummary` (`enable_note_numeric_stream = True`, `learned_temporal_dim = 32`):**
        Directly embeds HTR's Gorishniy periodic `log1p(v)` + gated `[ctx, val, ctx * val]`
        zero-initialized multi-query `ChunkNumberSummary` per chronological note onto per-note
        pooled `TinyOncBERT` embeddings (zero extra BERT pass), feeding a 5th `EventTransformer`
        (`note_num`) alongside `labs`, `vitals`, `encounters`, and `pros` into a 5-modality
        `CrossModalTimeline`. Works seamlessly on both hybrid EHR+notes cohorts and strictly
        notes-only charts (including cached `mmai/v23` v2 episodes and `nemotron_5000` 35%
        notes-only dropout episodes).
     3. **`mmai/v23` v2 Cache (`CACHE_FORMAT_VERSION = 2`) & Rebalanced 3-Way Replay:**
        `prepare_mmai_v23_cache_v8_h200.sh` adds compact memory-mapped sidecars (`num_embs`,
        `num_vals`, `num_pos`, `num_note_local`, `note_embs`, `note_days`, sparse CSR `lex_csr_*`,
        and `29` note-verified continuous clinical measurements & longitudinal deltas across ECOG,
        tumor cm, CBC/CMP labs, BP, BMI, PD-L1/Ki-67/TMB, tumor markers) strictly preserving
        `TinyOncBERT`-disjoint splits (`train_unseen` / `validation` / `test`, keeping `test`
        reserved). `run_longitudinal_option_b_v8_h200.sh` trains `1,500` steps on `sent_256_num_128_lex_64`
        with rebalanced `50%` pure-tabular replay / `25%` `mmai/v23` v2 / `25%` `nemotron_5000`
        (`35%` notes-only dropout) and tighter L2-SP anchor (`2e-4`) to combine raw-note numeric
        causality with `v6`-grade sparse tabular ATE calibration.
   - **Production 3-Stage Multimodal Pipeline (`scripts/train_multimodal_pfn_h200.sh`;
     see [design note](design_notes/frozen_head_multimodal_pfn.md)):**
     Consolidates the final architecture into a clean, self-contained 3-stage training recipe with
     **zero legacy warm-start chain**:
     1. **Stage 1 (frozen):** Distilled clinical text encoder (`TinyOncBERT`, `artifacts/tinyoncbert_6l_384d`).
     2. **Stage 2 (base head):** Pure-tabular causal foundation model (`SparseTabularCausalPFN`,
        `artifacts/tabular_causal_pfn_v5_h200`).
     3. **Stage 3 (from scratch, two-phase selective co-adaptation):** Trains the 5-stream
        `StructuredTemporalEncoder` (`labs`, `vitals`, `encounters`, `pros`, and chronological
        notes with HTR's `ChunkNumberSummary` + zero-init residual embedding adapters
        `--enable-text-adapter` for per-note and numeric-anchor states) cleanly from random
        initialization alongside **context-only correlation-deduplicated unhashed clinical TF-IDF**
        (`sent_256_num_128_tfidf_192`, `max_corr = 0.60`, `cand_vocab = 1500`):
        - **Phase 3a (steps `1..250`, frozen-head annealed warmup):** Holds `tabular_head`
          strictly frozen (`--tabular-freeze-steps 250`, `tabular_lr = 0.0`, `head_drift_rms = 0.0`,
          `0%` tabular replay → `50%` `mmai/v23` + `50%` `nemotron_5000`) while combining a
          `Z`-only auxiliary in-context loss (`--aux-z-loss-weight 0.35 → 0.0`) with a smooth
          affine linear ARD gate floor (`--learned-gate-floor 0.20 → 0.0`) so all 5 streams wake
          up cleanly without legacy warm-starts.
        - **Phase 3b (steps `251..1500`, selective gentle head co-adaptation):** Gently unfreezes
          `tabular_head` (`--tabular-lr 2e-5`, L2-SP `--anchor-weight 2e-4`) on a rebalanced 3-way
          mixture (`25%` `mmai/v23` + `25%` `nemotron_5000` + `50%` pure-tabular replay) with
          `--detach-head-on-notes-only` enabled — temporarily freezing `tabular_head` on noisy
          `notes_only` micro-steps so causal gradients train `ChunkNumberSummary` + residual
          adapters without inducing unmeasured-confounding CATE shrinkage on `tabular_head`.
          *(Pass `FREEZE_TABULAR_HEAD=1` / `--freeze-tabular-head` to run the permanent
          zero-drift frozen-head ablation evaluated in `artifacts/multimodal_causal_pfn`; see
          [design note §§6–7](design_notes/frozen_head_multimodal_pfn.md#6-empirical-outcome-of-the-completed-frozen-head-stage-3-run--next-step-design)
          for the verified empirical comparison showing `artifacts/multimodal_causal_pfn_coadapt`
          sweeping all 6 metrics on Suite 2 `N=800` [`0.1064 / +0.297 / risk 0.1596 / prop 0.1496`],
          setting new records on `mmai/v23` [`wr +0.1775`, `notes_only +0.092`], Stage-2 `seed101`
          [`0.1127 / r +0.490`], and Suite 3 `risk/prop` [`0.2211 / 0.2489`] with zero Suite-4
          tabular forgetting [`0.1799 / ate 0.0504`] and zero legacy warm-start.)*

```bash
# --- Production 3-Stage Multimodal CausalPFN (Self-Contained, Zero Legacy Warm-Start) ---
# Stage 3a (one-time note cache, ~10 min on H200; skipped if cache already exists):
python -m oci.longitudinal.mmai_v23 prepare \
  --output-dir artifacts/mmai_v23_multimodal_cache \
  --backbone-path artifacts/tinyoncbert_6l_384d

# Stage 3b (from-scratch 5-stream temporal+adapter training under frozen text + frozen tabular PFN):
./scripts/train_multimodal_pfn_h200.sh

# Full multimodal & tabular benchmark suite
./scripts/run_multimodal_eval_h200.sh

# Optional: refresh mmai/v23 factor vocabulary/matrices in-place on CPU without re-embedding notes
python -m oci.longitudinal.mmai_v23 rebuild-factors \
  --cache-dir artifacts/mmai_v23_multimodal_cache \
  --extraction-source /ksg/kehl_mm_data/mmai-clinical-extraction-v4

# Zero-shot evaluation on held-out MMAI v23 validation split (keeping --split test strictly reserved)
python -m oci.longitudinal.mmai_v23 evaluate \
  --cache-dir artifacts/mmai_v23_multimodal_cache --split validation \
  --tabular-run-dir artifacts/tabular_causal_pfn_v5_h200 \
  --option-b-run-dir artifacts/multimodal_causal_pfn --device cuda
```

Evaluation seeds come from the tier registry (`benchmarks/pfn_tiers.json`):
without `--seed`, `mmai_v23 evaluate` uses the `validation_final` seed and
`option_b evaluate` the `validation_final` seed and the validation part of the
Nemotron held-out designs (a salted hash of each design ID assigns a quarter
to `selection`). Option B's training-time dual evaluation uses the
`selection` seeds and designs, so checkpoint choice never sees the final
evaluation studies. Each evaluation JSON adds a `harness` block scored by
`oci/evaluation/cate_metrics.py` with an arm-mean baseline.
`scripts/eval_multimodal_suite.py` gives models rows without oracle columns
(and query rows without labels), runs classical baselines on Suites 2–4
(`--baselines NAMES`, `--no-baselines`), and builds Suite 4 features from the
cohort's measured-feature list, excluding unmeasured confounders and
post-treatment columns. See
[Evaluating the causal foundation models](pfn_evaluation.md).

`option_b train --preset NAME` takes every training setting from
`oci/longitudinal/option_b_presets.py`. Explicit flags override the preset, and
the run directory's `train_args.json` records them with the code hashes. A
run started from a preset resumes only with that preset and the same settings;
the device and worker counts may change. Like the tabular trainer, training first turns off
PyTorch's cuDNN attention backend, which leaked host memory on every step with PyTorch 2.15
([tabular PFN training](tabular_pfn.md)). Two presets are defined:

| Preset | Recipe |
|---|---|
| `coadapt_s1200_legacy` | The co-adapt run `artifacts/multimodal_causal_pfn_coadapt`: the default mode of `scripts/train_multimodal_pfn_h200.sh` with the `mmai_v23_option_b_v8_cache` episodes |
| `coadapt_fixed` | The same recipe and seed with the changes pre-registered in [Part A4](design_notes/pfn_sealed_preregistration.md); run by `scripts/train_coadapt_fixed_h200.sh` |

`coadapt_fixed` changes four settings:

* `--tabular-init-dir artifacts/tabular_causal_pfn_v5_fixed_h200` with
  `--tabular-init-checkpoint final`: the head starts from `checkpoint.pt`
  rather than `best_checkpoint.pt`. A format 2 head turns on the exact
  leave-one-out residuals and the X² mask in the hybrid head too.
* `--v23-unmeasured-conf-sign independent`: the Stream-A unmeasured confounder
  enters treatment and outcome with independent signs, drawn from a dedicated
  random stream, so the rest of each episode is unchanged.
* `--selection-heldout-root artifacts/heldout_v1` with
  `--selection-heldout-cohorts 16`: the selection CATE RMSE becomes the
  equal-weight mean of the Nemotron, Stream-A, and `heldout_bench` validation
  parts (`oci/longitudinal/heldout_selection.py`). The validation part uses 16
  cohorts per generator, spread evenly over the context sizes and chosen by a
  salted hash of the cohort ID.
