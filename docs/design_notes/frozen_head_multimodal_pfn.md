# Design note: frozen-head multimodal CausalPFN and the three-stage training pipeline

This note documents the architectural decisions, empirical diagnostics, and negative results
behind the production three-stage multimodal CausalPFN pipeline
([`scripts/train_multimodal_tabular_pfn_2026-12-09.sh`](../../scripts/train_multimodal_tabular_pfn_2026-12-09.sh),
[`oci/longitudinal/multimodal_pfn.py`](../../oci/longitudinal/multimodal_pfn.py),
[`oci/longitudinal/note_numbers.py`](../../oci/longitudinal/note_numbers.py)).

## 1. The three-stage production architecture

Early multimodal experiments chained multiple sequential fine-tuning runs together (an
earlier block-Ridge longitudinal model warm-starting a lean sentence-prototype run, which
in turn warm-started a numeric-stream run). That lineage is undesirable for a reproducible
pipeline: reproducing the final checkpoint should never require training superseded
architectures first.

The production recipe decouples foundation-model training into **three self-contained stages**
with no legacy warm-start chain:

1. **Stage 1 (frozen) — Clinical text encoder (`TinyOncBERT`):** Distilled domain-specific
   clinical language model (`22.7M` parameters) trained once on curated oncology notes with
   an exact note-cutoff manifest so downstream note corpora stay strictly patient-disjoint.
2. **Stage 2 (frozen) — Tabular causal foundation model (`SparseTabularCausalPFN`):**
   Pre-trained once on a pure synthetic structural causal model (SCM) prior covering sparse
   confounding, nonlinear thresholds, missingness indicators, null-HTE shrinkage, and
   higher-order interactions/epistasis. Frozen permanently thereafter (`--freeze-tabular-head`).
3. **Stage 3 (from scratch) — Multimodal temporal & note-numeric encoder:** Trains a
   lightweight 5-modality [`StructuredTemporalEncoder`](../../oci/longitudinal/multimodal_pfn.py)
   (`labs`, `vitals`, `encounters`, `pros`, and chronological notes enriched with HTR's
   [`ChunkNumberSummary`](../../oci/models/htr_number_summary.py) + zero-initialized
   residual embedding adapters) from random initialization directly underneath the frozen
   Stage-1 and Stage-2 models, alongside explicit unmixed text/numeric features.

## 2. Is there a fundamental ATE vs. CATE tradeoff?

A natural question arose during `S0/n5000/seed101` raw-note evaluations when different
configurations showed lower CATE RMSE / ATE bias alongside lower CATE Pearson `r`, or
higher `r` alongside slightly higher ATE bias. Detailed error decomposition showed that
**this was not a fundamental ATE-vs-CATE Pareto frontier**, but the combined effect of two
distinct, fixable artifacts:

1. **Accidental confounding sign-cancellation (the `no-Lex` RMSE illusion):**
   On `S0/n5000/seed101` (`N = 5,000`, `ate_true = +0.0622`, `true_sd = 0.1183`), true
   confounders are `age`, `sex`, and `baseline_nlr` (which is only explicitly written in
   ~54.5% of patient charts, leaving ~45.5% positive unmeasured confounding of `+0.149`).
   Because `sex` has negative confounding (`corr(T) * corr(Y) = -0.044`), omitting lexical
   features (`no-Lex`) left `sex` unadjusted so its negative bias partially canceled the
   unmeasured `baseline_nlr` positive bias — producing a deceptively tiny ATE bias (`+0.0179`)
   and CATE RMSE (`0.1031`) even while factual risk and propensity calibration degraded
   badly (`Risk RMSE 0.1907`, `Prop RMSE 0.2433` vs. `0.1662 / 0.2138` once `sex` was
   captured). Optimizing for accidental bias cancellation would fail on any cohort where
   confounder signs align rather than oppose.
2. **Tabular-head CATE over-shrinkage under noisy `notes_only` fine-tuning:**
   When `SparseTabularCausalPFN` was jointly fine-tuned on noisy `notes_only` episodes
   (where unobserved-to-text confounders create residual noise), the head responded by
   shrinking predicted ITE dispersion by `-18%` (`pred_sd: 0.0551 → 0.0452`) and gating down
   weaker categorical modifiers (`r: +0.525 → +0.368` on identical explicit features,
   partially recovered to `+0.444` by `ChunkNumberSummary`).

Once both artifacts were isolated — freezing the well-calibrated Stage-2 tabular head and
replacing blurry hashed `LexSVD` with correlation-deduplicated unhashed clinical TF-IDF —
**both factual calibration and individual-level CATE ranking improved together**
(`RMSE = 0.1352`, `MAE = 0.1112`, `ATE bias = +0.1002`, `r = +0.659`, `rho = +0.663`,
`Risk = 0.1674`, `pred_sd = 0.0962` from strictly raw notes with zero LLM extraction,
beating OCI's hours-long `Qwen3.6-35B` Stage-2 Ensemble on `RMSE`, `MAE`, `ATE bias`, and
`Risk RMSE` while approaching its `r = +0.678`).

### Empirical take-home from the completed 6-suite `MultimodalTabularPFN (2026-12-01)` evaluation

The full 6-suite post-training evaluation of `MultimodalTabularPFN (2026-12-01) (s1300)` (documented in
[`docs/longitudinal_experiments.md`](../longitudinal_experiments.md)) independently confirmed
both halves of this diagnosis:

- **What `v8`'s 5-modality numeric encoder proved:** On 14-note pan-cancer `mmai/v23`
  `validation` (`64` studies, identical explicit features), adding HTR's trainable
  `ChunkNumberSummary` stream cut CATE RMSE by `-0.0071` (`0.1305 → 0.1234`), raised overall
  `within_r` by **+52%** (`+0.105 → +0.160`), and achieved **2.3× higher `notes_only`
  `within_r`** (`+0.035 → +0.081`), winning all 4 DGP families. Rebalancing pure-tabular
  replay to `50%` also restored Suite-4 calibration to a new best `within_r = +0.257` and
  `prop_rmse = 0.1988`, alongside new records on OCI Stage-2 `seed102` (`0.1843 / r +0.674`),
  Suite-2 `risk_rmse` (`0.1622` @ `N=800`, `0.1893` @ `N=200`), and `epistatic_s8` (`0.0826`).
  Enabling balanced multi-note sentence extraction (`cap = 320`) also lifted even zero-shot
  `SparseTabularCausalPFN (2026-11-29) [sent_256]` on Suite 2 (`0.1112 / +0.218 → 0.1102 / +0.242`) and Suite 3
  (`0.1762 → 0.1751`).
- **What `v8`'s remaining gaps confirmed:** Even with 50% tabular replay and a tighter L2-SP
  anchor (`2e-4`), jointly updating `tabular_head` under noisy `notes_only` episodes still
  left residual head-shrinkage drag on `dense_50_50` (`wr +0.234` vs. frozen `SparseTabularCausalPFN (2026-11-29) +0.278`),
  `composite_var_width` (`0.1951` vs. `0.1904`), and `S0/n5000` raw notes (`r +0.444` vs.
  `+0.525` on identical explicit features) — confirming that freezing `tabular_head` outright
  is strictly cleaner than balancing replay ratios against noisy-note drift.

## 3. What to freeze versus what to train

Each subsystem's trainability in Stage 3 reflects its statistical role and failure modes:

| Subsystem | Stage-3 state | Rationale |
|---|---|---|
| **Clinical text backbone (`TinyOncBERT`)** | **Frozen (`eval()`)** | Backpropagating through BERT over `N = 5,000`-patient episodes incurs ~10× compute/VRAM overhead, breaks pre-embedded `mmai/v23` caching, and risks overfitting `22.7M` LM parameters to synthetic clinical phrasing. |
| **Residual embedding adapters (`_ResidualEmbeddingAdapter`)** | **Trainable** | Zero-initialized residual MLPs (`LayerNorm → Linear(384, 192) → GELU → zero-init Linear(192, 384)`) applied to per-note embeddings (`note_text_adapter`) and `[MASK]` numeric-anchor contexts (`num_anchor_adapter`). Adapt text representations end-to-end at full cache speed without BERT backprop. |
| **Tabular causal PFN head (`SparseTabularCausalPFN`)** | **Frozen (`--freeze-tabular-head`, `eval()`)** | Preserves exact Stage-2 ARD role calibration, eliminates `-18%` `notes_only` CATE shrinkage, guarantees zero tabular forgetting (`head_drift_rms = 0.0`), and eliminates pure-tabular replay so **100%** of Stage-3 micro-steps train multimodal/notes-only episodes. Gradient checkpointing on `study_layers` stays active whenever `context.requires_grad` flows back into `Z`. |
| **5-modality temporal & numeric encoder (`StructuredTemporalEncoder`)** | **Trainable (from scratch)** | Learns cross-modal temporal dynamics (`labs`, `vitals`, `encounters`, `pros`) plus HTR's periodic `log1p(v)` [`ChunkNumberSummary`](../../oci/models/htr_number_summary.py) over chronological notes (`32` learned columns `Z` always included in ARD nuisance/CATE screening). On raw `S0/n5000/seed101` notes, ablating `ChunkNumberSummary` alone cost `-0.076` `r` and `+0.0040` RMSE. |

## 4. Solving the frozen-PFN ARD cold-start without legacy warm-starts

Training `StructuredTemporalEncoder` from scratch underneath a **frozen** `SparseTabularCausalPFN`
head introduces a specific optimization hazard:

- Stage-2 `SparseTabularCausalPFN` was explicitly trained to detect pure-noise columns and
  crush their ARD gates (`g_e`, `g_m`, `g_tau`) toward `1e-3` (`sigmoid(-7)`).
- At step 0, a randomly initialized temporal encoder outputs 32 near-random projections
  sitting alongside `592` strong explicit columns (`SentKM-256 + NumKM-128 + DedupTFIDF-192`).
  Frozen ARD gates immediately suppress those 32 columns and keep them out of `attn_slots`,
  attenuating early gradients into the `EventTransformer`s and `ChunkNumberSummary`.

Stage 3 resolves this cleanly inside a single self-contained run via a **250-step linearly
annealed warmup** (`--temporal-warmup-steps 250`), with zero extra inference parameters and
zero overhead once `step > 250`:

1. **`Z`-only auxiliary in-context loss (`--aux-z-loss-weight 0.35 → 0.0`):**
   Reuses the already-computed 32-d `(Z_ctx, Z_q)` in a second lightweight forward pass
   through the frozen tabular head with empty explicit features (`p_exp = 0`). Because
   `p = 32` (versus `624`), compute overhead is `< 5%` during warmup and `0%` afterward.
   This forces all 5 temporal encoders (4 structured modalities and the note-numeric stream) to recover real patient-level causal state natively aligned to
   the frozen tabular head; once the weight anneals to `0.0`, steps `251..1500` specialize
   `Z` purely on residual longitudinal and numeric signal missed by explicit features.
2. **Smooth affine linear ARD gate floor (`--learned-gate-floor 0.20 → 0.0`):**
   During training only (strictly bypassed in `eval()` mode), transforms linear ARD gates on
   the 32 learned columns via `g_eff = floor + (1 - floor) * g` (masked by `valid_col`).
   Unlike a hard `clamp_min`, the affine transform preserves a smooth non-zero slope
   `1 - floor` everywhere while guaranteeing non-attenuated step-1 gradients through the
   differentiable ARD ridge solvers.

## 5. Explicit raw-note representation & rejected alternatives

`sent_256_num_128_tfidf_192` combines three complementary zero-LLM explicit channels:

1. **`SentKM-256`:** Context-fitted spherical k-means MaxSim over balanced multi-note
   `TinyOncBERT` clauses (`cap = 320` clauses/patient). Captures paraphrased semantic prose.
2. **`[MASK]`-anchored `NumKM-128` (`tau = 0.70`):** Replaces numeric values with
   whitespace-padded `[MASK]` before `TinyOncBERT` encoding so contextual anchor states are
   value-invariant (`"Age 52"` and `"Age 81"` cluster together), then populates latest
   `float32` scalar values with genuine `NaN` missingness. Recovers continuous measurements
   unsupervised (`age r = 0.9979`, `creatinine_clearance r = 0.9999`, `baseline_nlr r = 1.0000`).
3. **Context-only correlation-deduplicated unhashed 1–2gram clinical TF-IDF (`192` cols,
   `max_corr = 0.60`, `cand_vocab = 1500`):** Preserves sharp single-column clinical
   modifiers that lack main effects (`brain metastases`, `parietal`, `first-line`, `adjuvant`)
   without hash collisions, while greedily stripping collinear pronoun/synonym duplicates on
   context rows only (`extract_dedup_tfidf_features`; cached `mmai/v23` episodes apply
   `project_dedup_tfidf_from_dense` to existing `lex_csr_*` memmaps with zero cache rebuild).

### Negative results (explicitly tested and rejected on `S0/n5000/seed101`)

To prevent wasted future iterations, four plausible alternatives were tested under identical
5-fold frozen `SparseTabularCausalPFN (2026-11-29)` raw-note evaluation (baseline `+Lex64`: `RMSE = 0.1312`, `r = +0.525`)
and **rejected**:

- **Finer unsupervised `SentKM-1024` (`RMSE = 0.1377`, `r = +0.442`):** Fragmented recurring
  clinical phrasing across tiny sparse clusters and crowded `top_k_cate`, losing `-0.083` `r`.
- **Cross-fitted dense L2 Ridge meta-features over `LexHash-2048` / `SentKM-1024`
  (`r = +0.500` / `+0.463`, or `+0.374` combined with `SentKM-1024`):** Dense L2 averaging
  over 2,048 colliding hash buckets created noisy pseudo-modifiers that stole ARD gate mass.
- **Un-deduplicated unhashed `TFIDF-500/1000/1500` (`RMSE = 0.1450–0.1542`, `r = +0.594–0.634`,
  `bias = +0.107–0.113`):** Inspection of Fold-0 role rankings revealed **9 redundant
  collinear `sex` n-grams** (`male`, `male with`, `year-old male`, `he`, `mr`, `illness mr`,
  `year-old female`, `ms`, `illness ms`) crowding `top_k_nuis = 48` and displacing true
  confounders/modifiers. Greedy context-only correlation pruning monotonically repaired every
  metric (`c = 0.75 → 0.65 → 0.60` lifted `r` from `+0.619 → +0.646 → +0.659` and lowered
  `RMSE` from `0.1404 → 0.1369 → 0.1352`).
- **Keeping hashed `LexSVD-64` alongside deduplicated TF-IDF (`dedup256_c075 + LexSVD-64`:
  `RMSE = 0.1398`, `r = +0.614` vs. `0.1395 / +0.627` without it):** Redundant hashed SVD
  slightly diluted CATE ranking and was dropped cleanly (`lex_svd_dim = 0`).

## 6. Empirical outcome of the completed frozen-head Stage-3 run & next-step design

The full `1,500`-step frozen-head run (`artifacts/multimodal_causal_pfn`, `best_checkpoint.pt`
at `step 100`, `head_drift_rms = 0.0` at every step) and all three post-training evaluations
(`eval_n5000_1000studies.json`, `eval_v23_validation.json`, `eval_full_suite/`) produced a
clean, decisive controlled comparison across three regimes: (1) zero-shot frozen
`SparseTabularCausalPFN (2026-11-29) [sent_256_num_128_tfidf_192]`, (2) 3-stage **frozen-head** multimodal (`s100`), and
(3) 3-stage **unfrozen-head** `MultimodalTabularPFN (2026-12-01) (s1300)`:

| Benchmark | `SparseTabularCausalPFN (2026-11-29) [DedupTFIDF-192]` *(zero-shot)* | **Frozen-Head Stage 3 (`s100`)** | **Unfrozen `MultimodalTabularPFN (2026-12-01) (s1300)`** |
|---|---:|---:|---:|
| `mmai/v23` `validation` (`64` studies) | `0.1284 / wr +0.122` *(notes-only `+0.049`)* | `0.1284 / wr +0.122` *(notes-only `+0.058`)* | **`0.1234 / wr +0.160`** *(notes-only **`+0.081`**)* |
| Suite 2: `22` Realistic Full-LLM (`N=800`) | `0.1120 / wr +0.259 / prop 0.1562` | `0.1120 / wr +0.252 / prop 0.1569` | **`0.1075 / wr +0.272 / pr +0.793`** |
| Suite 2: `22` Realistic Full-LLM (`N=200`) | **`0.1318 / wr +0.074 / pr +0.658`** | **`0.1318 / wr +0.069 / pr +0.659`** | `0.1359 / wr +0.085 / risk 0.1893` |
| Suite 3: `composite_var_width` / `dense_50_50` | `0.1904 (+0.298)` / **`0.1966 (+0.300)`** | **`0.1901 (+0.303)`** / `0.1969 (+0.293)` | `0.1951 (+0.288)` / `0.2003 (+0.234)` |
| Suite 3: `epistatic_s8` / `nonparametric_s10` | `0.0908 (+0.023)` / `0.2151 (+0.385)` | `0.0905 (+0.027)` / `0.2165 (+0.375)` | **`0.0826`** / `0.2161` (**`+0.406, pr +0.809`**) |
| Suite 1 (`seed102`) / Suite 4 (`51` tabular) | `0.1927 (+0.638)` / `0.1798 (+0.251)` | `0.1927 (+0.638)` / `0.1798 (+0.251)` *(0 drift)* | **`0.1843 (+0.674)`** / `0.1801` (**`+0.257`**) |
| `nemotron_5000` `1,000`-study (`N=5,000`) | — | `0.0869 / wr +0.405 / pr +0.802` | **`0.0828 / wr +0.454 / pr +0.823`** |

### Verified diagnosis (what worked vs. what saturated)

1. **Confirmed wins of the new components:**
   - **`sent_256_num_128_tfidf_192` is strictly superior zero-shot** on `mmai/v23`
     (`0.1305 → 0.1284`, `+40%` `notes_only` `within_r`), `Suite 2 N=200` (new record `0.1318`),
     `dense_50_50` (`0.1966 / +0.300 / prop 0.2736`), `composite_var_width` (`0.1901 / +0.303`),
     and `S0/n5000` raw notes (`r = +0.659`, `RMSE = 0.1352`).
   - **Zero tabular drift (`head_drift_rms = 0.0`)** held across all `1,500` steps.
   - **The 250-step annealed warmup solved cold-start gradient deadlock:** Checkpoint weight
     norms confirmed healthy non-zero learning across every zero-initialized module
     (`note_number_summary.output.weight`: `0 → 0.576 [s100] → 0.961 [s1500]`;
     `note_text_adapter.fc2.weight`: `0 → 0.462 → 1.358`; `num_anchor_adapter.fc2.weight`:
     `0 → 0.637 → 1.082`).
2. **Confirmed limitation of 100% freezing `tabular_head` (`tabular_lr = 0.0`):**
   - Even with healthy gradients into `StructuredTemporalEncoder` and `ChunkNumberSummary`,
     keeping `tabular_head` **completely frozen** left `Frozen-Head (s100)` virtually tied with
     zero-shot `SparseTabularCausalPFN (2026-11-29) [same features]` across `mmai/v23` (`0.1284 vs 0.1284`, modest `notes_only`
     `within_r` lift `+0.049 → +0.058`), Suite 2 (`0.1120 vs 0.1120`), and Suite 3
     (`0.1762 vs 0.1758`), while trailing unfrozen `v8` substantially on `mmai/v23` (`-0.0050`),
     Suite 2 `N=800` (`-0.0045`), and the `1,000`-study held-out (`-0.0041`).
   - **Root cause:** Stage-2 `SparseTabularCausalPFN` was pre-trained exclusively on sparse
     univariate synthetic tables where each causal variable occupies a sharp scalar column.
     Without gentle head co-adaptation (`role_encoder`, ARD gates, and residual `Two-Way TabPFN`
     study layers), the frozen head down-weights dense composite `32`-d learned temporal columns
     `Z` whenever explicit columns are present, and cannot adapt to the joint correlation geometry
     of `[structured + SentKM + NumKM + DedupTFIDF + Z]`.
3. **Implemented unified recipe (`scripts/train_multimodal_tabular_pfn_2026-12-09.sh`, `artifacts/archive/MultimodalTabularPFN_2026-12-03`):**
   - Implemented directly in `oci/longitudinal/multimodal_pfn.py` via `--tabular-freeze-steps 250`
     and `--detach-head-on-notes-only` as a **two-phase self-contained Stage 3** (preserving
     zero legacy warm-starts; `FREEZE_TABULAR_HEAD=1` retains the permanent frozen-head option):
     - **Phase 3a (steps `1..250`, frozen head + annealed warmup):** Holds `tabular_head`
       strictly frozen (`lr = 0`, `head_drift_rms = 0`, `0%` tabular replay) while waking up
       the from-scratch 5-modality encoder (`ChunkNumberSummary` + residual adapters) via
       `aux_z_loss` (`0.35 → 0.0`) and `learned_gate_floor` (`0.20 → 0.0`) without exposing
       `tabular_head` to step-0 random `Z` noise.
     - **Phase 3b (steps `251..1500`, selective gentle head co-adaptation):** Gently unfreezes
       `tabular_head` (`tabular_lr = 2e-5`, L2-SP `anchor_weight = 2e-4`, `50%` pure-tabular
       replay / `25%` `mmai/v23` / `25%` `nemotron_5000`) on `sent_256_num_128_tfidf_192`, while
       **temporarily freezing `tabular_head` on noisy `notes_only` micro-steps**
       (`--detach-head-on-notes-only`: backpropagating `notes_only` loss through the head into
       the 5-modality encoder and adapters only, with exact zero head parameter gradients) so the
       head learns to route `Z` and multimodal structure without incurring `v8`'s `-18%`
       `notes_only` CATE shrinkage.

## 7. Empirical validation of the 2-phase selective co-adaptation pipeline (`artifacts/archive/MultimodalTabularPFN_2026-12-03`)

Running [`scripts/train_multimodal_tabular_pfn_2026-12-09.sh`](../../scripts/train_multimodal_tabular_pfn_2026-12-09.sh)
cleanly from scratch (`1,500` steps in `12.82h` on 1× H200, `best_checkpoint.pt` at `step 1,200`,
zero legacy warm-start) confirmed every hypothesis from Section 6:

- **Phase 3a (`s1..250`):** `max_head_drift_rms = 0.0`, `tabular_lr = 0.0`, `0%` tabular replay;
  woke up the 5-modality encoder, `ChunkNumberSummary`, and both residual adapters cleanly.
- **Phase 3b (`s251..1500`):** Immediately broke the frozen-head ceiling by step `300`
  (`sel = 0.0979`, beating the entire 1,500-step frozen-head run `0.0987` in 50 steps) and
  converged smoothly to `sel = 0.0955` (`s1,200`) with `1.71 / 8` detached `notes_only`
  micro-steps/step, `-20%` smaller head drift than `v8` (`0.000321` vs. `0.000401`), and
  **higher** pure-tabular `role_auroc` (`0.8332`) than step-0 frozen `SparseTabularCausalPFN (2026-11-29)` (`0.8326`).

| Benchmark | `SparseTabularCausalPFN (2026-11-29) [DedupTFIDF-192]` | `Frozen-Head (s100)` | `MultimodalTabularPFN (2026-12-01) (s1300)` | **`2-Phase Selective Co-Adapt (s1200)`** |
|---|---:|---:|---:|---:|
| **Suite 1: Stage-2 `seed101`** *(RMSE / `r` / `rho`)* | `0.1221 / +0.447 / +0.410` | `0.1221 / +0.447 / +0.410` | `0.1185 / +0.416 / +0.404` | **`0.1127 / +0.490 / +0.477`** *(new best!)* |
| **Suite 2: `22` Full-LLM (`N=800`)** *(cate / `wr` / risk / prop)* | `0.1120 / +0.259 / 0.1642 / 0.1563` | `0.1120 / +0.252 / 0.1643 / 0.1569` | `0.1075 / +0.272 / 0.1622 / 0.1573` | **`0.1064 / +0.297 / 0.1596 / 0.1496`** *(sweeps all 6!)* |
| **Suite 3: `65` Complex Full-LLM** *(cate / `pr` / risk / prop)* | `0.1757 / +0.716 / 0.2242 / 0.2507` | `0.1762 / +0.714 / 0.2246 / 0.2507` | `0.1768 / +0.725 / 0.2243 / 0.2527` | **`0.1751 / +0.727 / 0.2211 / 0.2489`** *(new best risk/prop!)* |
| **Suite 4: `51` Tabular (`[tab-head]`)** *(cate / `pr` / ate)* | **`0.1798`** / `+0.627` / **`0.0500`** | **`0.1798`** / `+0.627` / **`0.0500`** | `0.1801` / **`+0.630`** / `0.0518` | `0.1799` / `+0.629` / `0.0504` *(new best `S10`)* |
| **`mmai/v23` `validation` (`64`)** *(cate / `wr` / prop)* | `0.1284 / +0.122 / 0.1836` | `0.1284 / +0.122 / 0.1842` | **`0.1234`** / `+0.160` / `0.1833` | `0.1237` / **`+0.1775` / `0.1817`** *(new best `wr`/`prop`!)* |
| ↳ `v23` `hybrid` / `notes_only` `wr` | `+0.196` / `+0.049` | `+0.187` / `+0.058` | `+0.239` / `+0.081` | **`+0.263` / `+0.092`** *(notes-only `prop 0.1997`!)* |
| **`nemotron_5000` `1,000`-study** *(cate / `wr` / ate)* | — | `0.0869 / +0.405 / 0.0295` | `0.0828` / **`+0.454`** / `0.0280` | **`0.0827`** / `+0.451` / **`0.0278`** *(0 unseen-cancer drop)* |
| **`S0/n5000/seed101` Raw Notes (`N_ctx=4k`, 5 folds, zero LLM)** *(RMSE / `r` / `rho` / prop)* | **`0.1348 / +0.665 / +0.669`** / `0.2102` | `0.1366 / +0.634 / +0.645` / `0.2102` | `0.1364 / +0.444 / +0.463` / `0.2135` | `0.1378 / +0.613 / +0.621` / **`0.2086`** *(+0.169 `r` over `v8`!)* |

*(Note on `S0/n5000/seed101` raw notes, `artifacts/archive/MultimodalTabularPFN_2026-12-03/eval_n5000_s0_seed101.json`, `124.8s` total on H200: on this single-baseline `N_ctx = 4,000` cohort, all three `sent_256_num_128_tfidf_192` pipelines beat OCI's hours-long `Qwen3.6-35B` Stage-2 Ensemble [`0.1452 / MAE 0.1228 / bias +0.1150 / Risk 0.1685`] on RMSE/MAE/bias and leap `+0.169` to `+0.221` Pearson `r` over `MultimodalTabularPFN (2026-12-01) [+Lex64]`; untouched `SparseTabularCausalPFN (2026-11-29) [DedupTFIDF-192]` beats both `Co-Adapt` and `Frozen-Head [E2E]` on every metric except Propensity [`RMSE 0.1348 / r +0.665 / rho +0.669 / sd 0.0971`, within `0.013 r` of OCI's LLM pipeline in `~84s`], because Phase-3b co-adaptation on noisy hybrid multimodal episodes still added CATE conservatism that attenuated `Cr` modifier gating at `N_ctx = 4,000` [`sd 0.0971 → 0.0769`], and `always_screen_learned_cols=True` injects 32 unused dense temporal `Z` columns even on static-baseline cohorts.)*

This closes the design loop cleanly: **Phase-3a frozen-head warmup** removes the need for any
legacy warm-start chain, **Phase-3b gentle co-adaptation** unlocks full utilization of the 32
learned temporal/numeric columns `Z` and `[SentKM + NumKM + DedupTFIDF]`, and
**`--detach-head-on-notes-only`** prevents unmeasured-confounding `notes_only` episodes from
shrinking the Stage-2 tabular head's CATE calibration.
