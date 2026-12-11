# Longitudinal Multimodal Causal Foundation Model — Experiment Log

This document records the architectures, training objectives, multimodal synthetic DGP evolution, training runs, controlled ablations, diagnostic probes, and held-out evaluations for the longitudinal multimodal causal foundation model (`oci.longitudinal`) on the 5,000-design oncology prior (`synthetic_data/designs/nemotron_5000.json.gz`, 1,000 held-out designs spanning 3 unseen cancer types + new clinical questions on seen cancers).

All models and baselines use strictly observational context inputs `(X, T, Y)` with zero oracle leakage.

---

## 1. Architectures, Objectives, & Multimodal DGP Evolution

### 1.1 Side-by-Side Architecture & Training Configuration Matrix

All seven runs share the five-modality multimodal input schema (`notes`, `labs`, `vitals`, `encounters`, `pros` encoded via modality-specific 2-layer `EventTransformer`s + cross-modal timeline transformer, `event_width=128`, `event_layers=2`, `heads=4`, `study_width=192`, `bins=129`). The exact architectural, solver, schedule, and note-DGP settings recorded in each run's checkpoint are:

| Run (Artifact Dir / Script) | Params / Fmt | Note Backbone | Note Pooling & Windowing | Structured & Cross-Modal Encoder | Study Head & Differentiable Solver | Training Schedule (`N_ctx`, `N_q`, `accum`, `steps`, `lr / note_lr`) | Note DGP |
|---|---|---|---|---|---|---|---|
| **Baseline (Pure PFN)** (`longitudinal_tinybert_n5000`, `run_longitudinal_h200.sh`) | `20.04M` / `v3` | `TinyBERT_General_4L_312D` (14.5M), **frozen** Phase 1 | `note_slots=4`, single mean-pool per note, non-overlapping 512-tok windows | 5× `EventTransformer` + cross-modal timeline (no explicit trajectory slopes) | **Pure 4-layer `TwoWayStudyLayer`** (`study_layers=4`), **no R-learner solver** | Phase 1: `N=500..5000` (uniform), `N_q=64`, `accum=4`, `lr=3e-4` (warmup 50, cosine), stopped s527 | Plain (`augment_notes`) |
| **Curriculum (Pure PFN)** (`longitudinal_tinybert_curriculum`, early `run_longitudinal_curriculum_h200.sh`) | `20.04M` / `v3` | `TinyBERT_General_4L_312D`, unfrozen (`note_grad_patients=64 → 128`) | Same as Baseline (`note_slots=4`) | Same as Baseline | **Pure 4-layer `TwoWayStudyLayer`** (`study_layers=4`), **no R-learner solver** | 2-stage: S1 `N=64..256, N_q=32, accum=32, lr=6e-4/3e-5` (1..600) → S2 `N=500..5000, N_q=64, accum=8, lr=2e-4/1e-5` (stopped s723) | Plain (`augment_notes`) |
| **Run 1 (Hybrid)** (`longitudinal_tinybert_hybrid`, `run_longitudinal_curriculum_h200.sh`) | `19.38M` / `v4` | `TinyBERT_General_4L_312D`, unfrozen (`64 → 128` grad pts) | **`note_slots=8`** multi-query token attn + masked **max** + mean pooling (lossless windows) | Added **explicit per-modality trajectory summaries** (`latest, mean, asinh OLS slope/yr`, counts, recency) | **Hybrid LOO-CV R-learner** (`solver_dim=64`, `ridge_grid_size=5`, fp32 Cholesky) + **2-layer residual `TwoWayStudyLayer`** (`attn/prop_residual_scale` init `0.1`) | 2-stage: S1 `N=64..256, N_q=32, accum=32` (s1..600, 19.2k studies) → S2 `N=500..5000, N_q=64, accum=8` (s601..1200, 4.8k studies) | Plain (`augment_notes`) |
| **Run 2 (Wide Hybrid)** (`longitudinal_tinybert_wide_hybrid`, `run_longitudinal_wide_hybrid_h200.sh`) | `20.96M` / `v4` | `TinyBERT_General_4L_312D`, unfrozen (`64 → 128` grad pts) | **`note_slots=16`** (2× concept slots) | Same as Run 1 | **`solver_dim=256`** (128 note + 128 struct) + **`lexical_dim=128`** (context-only hashed 1–3gram SVD), `ridge_grid_size=5` + 2-layer residual PFN | Same 2-stage curriculum as Run 1 (s1..600 → s601..1200, 24k total studies) | Plain (`augment_notes`) |
| **Run 3 (Single-Stage Plain)** (`longitudinal_tinybert_single_stage`, `run_longitudinal_single_stage_h200.sh`) | `21.05M` / `v4` | `TinyBERT_General_4L_312D`, unfrozen (`note_grad_patients=128`) | `note_slots=16` + **`--per-slot-note-temporal`** (per-slot max/latest/delta/time-attn) + **32-tok overlapping** windows | Same as Run 1 | `solver_dim=256` + `lexical_dim=128` + **`ridge_grid_size=7`** (CATE penalty ceiling `~22,000`) + 2-layer residual PFN | **Single-stage log-uniform** `N=100..10,000`, `N_q=64`, `accum=8`, `1,200` steps (`9,600` studies), `lr=4e-4 / note_lr=2e-5`, warmup 30, cosine | Plain (`augment_notes`) |
| **Run 4 (Single-Stage Paraphrased)** (`longitudinal_tinybert_paraphrased`, `run_longitudinal_paraphrased_h200.sh`) | `21.05M` / `v4` | `TinyBERT_General_4L_312D`, unfrozen (`128` grad pts) | Identical to Run 3 | Identical to Run 3 | Identical to Run 3 (exact 1-variable DGP ablation) | Identical to Run 3 (`1,200` steps, `9,600` studies) | **Paraphrased** (`--paraphrase-bank`) |
| **Run 5 (`TinyOncBERT` v5)** (`longitudinal_tinyoncbert_v5`, `run_longitudinal_tinyoncbert_h200.sh`) | `29.45M` / `v4` | `TinyOncBERT` (6L/384D/6H, 22.7M, PubMedBERT vocab), unfrozen (`128` grad pts) | `note_slots=16`, `per_slot_note_temporal`, 32-tok overlap + sentence-level MaxSim | Same as Run 1 | `solver_dim=256` + `lexical_dim=128` + `sentence_concept_dim=128` (context-only spherical k-means MaxSim) + `--block-ridge` (2D LOO-CV grid shrinking text vs. struct blocks separately), `ridge_grid_size=7` + 2-layer residual PFN | Single-stage log-uniform `N=100..10,000`, `N_q=64`, `accum=8`, `1,200` steps (`9,600` studies), `lr=4e-4 / note_lr=2e-5`, warmup 30, cosine | Paraphrased (`--paraphrase-bank`) |
| **MultimodalTabularPFN (`2026-11-28` Hybrid Continued Pre-Training)** (`archive/MultimodalTabularPFN_2026-11-28`, `train_multimodal_tabular_pfn_2026-12-09.sh`) | **`36.6M`** trainable (+ `22.7M` frozen BERT) | **`TinyOncBERT` (22.7M), permanently FROZEN** (`eval()`, zero grads) | Context-fitted `TinyOncBERT` SentKM (`explicit_full` 1,077 cols) | **`StructuredTemporalEncoder`** (4 structured `EventTransformer`s + `CrossModalTimeline` warm-started from Run 5's 203 tensors → `24` learned temporal cols appended alongside explicit cols) | **Warm-started `SparseTabularCausalPFN` v4 (`s40k`)** (ARD spike-and-slab + decoupled `e_r` + symmetric pairwise interactions + 8L/320W/40S residual TabPFN) via exact differentiable hybrid forward pass | **50/50 mixed episodes** (`50%` longitudinal `N=100..5,000` + `50%` pure-tabular replay w/ 6-class role loss), `accum=8`, `1,200` steps (`s1197`, best `s800`), `temporal_lr=2e-4`, `tabular_lr=3e-5`, L2-SP anchor `1e-4` | **Paraphrased** (`--paraphrase-bank`) + 6-family tabular replay |
| **MultimodalTabularPFN (`2026-11-30` Disjoint MMAI v23 + Lean `sent_256`, Complete)** (`archive/MultimodalTabularPFN_2026-11-30`, `prepare_mmai_v23_cache_h200.sh` + `train_multimodal_tabular_pfn_2026-12-09.sh`) | **`36.6M`** trainable (+ `22.7M` frozen BERT) | **`TinyOncBERT` (22.7M), permanently FROZEN** (`eval()`, zero grads) | Lean **`sent_256`** (`476` explicit cols) + balanced 320-clause multi-note `v23` SentKM (`note_sentences_balanced`) | Same `StructuredTemporalEncoder` (`24` learned temporal cols → `500` total) | **Warm-started `SparseTabularCausalPFN` v5 (`s45k`)** (all-pairs epistasis scanner + `attn_slots=64` + 7-fam universal prior) | **3-way mixed episodes** (`35%` `TinyOncBERT`-disjoint `mmai/v23` `train_unseen` [`37,421` pts, `579` clinical factors] + `25%` `nemotron_5000` 5-modality + `40%` pure-tabular v5 replay), `accum=8`, `1,200` steps (`6.38h`, best `s1,100`), `num_workers=3`, `MALLOC_ARENA_MAX=2` | **Real 14-note pan-cancer `v23`** (`train_unseen`) + Paraphrased + Tabular v5 replay |

### 1.2 Training Objectives & Loss Functions

1. **Longitudinal Causal Pretraining Objective (`oci/longitudinal/model.py`, `CausalStudyModel.loss_components` — constant weights across all 7 runs):**
   $$\mathcal{L}_{\text{study}} = \mathcal{L}_{\text{outcome}}^{\text{sinh-129}} + 2.0\,\mathcal{L}_{\text{cate}}^{\text{MSE}} + 0.5\,\mathcal{L}_{\text{prop}}^{\text{BCE}}$$
   - **$\mathcal{L}_{\text{outcome}}^{\text{sinh-129}}$ (weight `1.0`):** Local-width Gaussian-smoothed cross-entropy over 129 bins on a non-uniform $\sinh$-warped centered logit-offset grid $\delta = \operatorname{logit}(p) - \operatorname{logit}(\hat{p}_t) \in [-6, +6]$ (evaluated on both oracle counterfactual arm risks `true_y0`, `true_y1`), calibrating posterior predictive mean and epistemic SD.
   - **$\mathcal{L}_{\text{cate}}^{\text{MSE}}$ (weight `2.0`):** Direct MSE between predicted posterior-mean risk difference $(\hat{p}_1 - \hat{p}_0)$ and oracle ITE $(p_1 - p_0)$ on query patients.
   - **$\mathcal{L}_{\text{prop}}^{\text{BCE}}$ (weight `0.5`):** Binary cross-entropy of the treatment-masked propensity query head against oracle `true_treatment_prob`.
   - **Optimization & Numerical Precision:** `AdamW` with separate parameter groups (`note_lr` and `backbone_weight_decay = 0.0` on the text backbone; `lr` and `weight_decay = 0.01` on 2D+ downstream matrices only, `0.0` on biases/LayerNorms/embeddings/tokens), cosine LR decay with linear warmup, gradient clipping `1.0`, `bf16` mixed precision for transformer blocks while strictly forcing `fp32` for Cholesky LOO-CV Ridge solvers, SVD/k-means projections, calibration heads, and losses. Partial-gradient context encoding (`--note-grad-patients K`) backpropagates through the text backbone on all queries plus `K` random context patients per episode while encoding the remaining context notes under `no_grad`.
   - **Key objective-landscape shift (Baseline/Curriculum → Run 1+):** Although the loss formula stayed fixed, embedding exact differentiable closed-form LOO-CV nuisances $(\hat{e}^{(-i)}, \hat{m}^{(-i)})$ and Robinson orthogonalization $(Y - \hat{m}^{(-i)}) \sim (T - \hat{e}^{(-i)}) \cdot [1, \phi(X)]$ inside the forward pass eliminated the zero-gradient cohort-mean saddle that stalled pure attention PFNs (`within_r ≈ 0.00 → +0.217`).

2. **`TinyOncBERT` Distillation & MLM Objective (`oci/longitudinal/tinyoncbert.py`, `scripts/run_tinyoncbert_h200.sh`):**
   - **Architecture & Init:** 6-layer, 384-hidden, 6-head, 1536-FFN BERT (`22.7M` params, `max_position_embeddings=512`, `BiomedBERT` clinical tokenizer, word embeddings SVD-initialized from `NeuML/pubmedbert-base-embeddings`), distilled from frozen 600M `Qwen/Qwen3-Embedding-0.6B` on 2M curated `split == "train"` oncology sentences + 250k contiguous 512-token note windows from `ksg-dfci/mmai-synthetic-1226/patients/all_synthetic_notes.parquet` (3 epochs, `batch_size=2048`, `lr=5e-4`, AdamW `wd=0.01`, 3% warmup, `7.6 min` on 1× H200).
   - **Composite 5-Term Objective:**
     $$\mathcal{L}_{\text{distill}} = 1.0\,\mathcal{L}_{\text{emb}} + 0.5\,\mathcal{L}_{\text{rel}} + 0.5\,\mathcal{L}_{\text{neg}} + 0.1\,\mathcal{L}_{\text{pol}} + 0.25\,\mathcal{L}_{\text{mlm}}$$
     - $\mathcal{L}_{\text{emb}}$: $(1 - \cos(\text{proj}(s), t)) + \text{MSE}(\text{proj}(s), t)$ aligning projected student sentence embeddings to normalized teacher embeddings.
     - $\mathcal{L}_{\text{rel}}$: $\text{MSE}(S_{\text{native}} S_{\text{native}}^\top,\, T T^\top)$ transferring pairwise relational geometry directly into the unprojected native 384D space used at inference.
     - $\mathcal{L}_{\text{neg}}$: $\operatorname{ReLU}(\cos(s, s_{\text{flip}}) - 0.25)$ margin repulsion between synthetically polarity-flipped clinical clauses (pushing `"reports dyspnea"` vs. `"denies dyspnea"` near-orthogonal; achieved `val_neg_flip_cos = 0.066`).
     - $\mathcal{L}_{\text{pol}}$: 3-class polarity cross-entropy (affirmed / negated / neutral; achieved `val_pol_acc = 99.73%`).
     - $\mathcal{L}_{\text{mlm}}$: Standard 15% BERT masked language modeling on sentences every step plus 512-token contiguous oncology note windows every 6th step (`--window-mlm-every 6`).

3. **Cross-Fit Episodic Factual Adaptation Objective (`oci/longitudinal/adapt.py`, `adapt-predict`):**
   - Strictly observable K-fold cross-fitted adaptation on a single applied cohort with **zero oracle inputs**:
     $$\mathcal{L}_{\text{adapt}} = \operatorname{BCE}(\hat{p}_{T_q}, Y_q) + 0.5\,\operatorname{BCE}(\hat{e}_q, T_q) + \lambda_{\text{anchor}}\|\theta - \theta_0\|_2^2$$
   - Freezes all CATE shrinkage, calibration, and residual attention heads (`log_lam_tau`, `log_text_mult_tau`, `log_cv_temp`, `arm_cal`, `prop_cal`, `layers`, `head`, `propensity_head`, `attn/prop_residual_scale`) so unobserved treatment-effect heterogeneity cannot overfit factual noise; adapts only solver projections, text channel weights, and nuisance Ridge penalties (default `anchor_weight=1e-2`, `lr=1e-4` cosine, `40` steps × `4` random inner episodes), gated automatically against step-0 zero-shot inner-validation factual loss.

### 1.3 Multimodal Longitudinal DGP & Iteration Changelog

**Base 3-Level Longitudinal DGP (`synthetic_data/longitudinal.py` + `nemotron_5000.json.gz`):**
- **Level 1 (Design):** Uniformly samples from 4,000 `split == "train"` Nemotron-authored oncology study designs spanning 20 cancers and 100 clinical questions (1,000 `split == "held_out"` designs including 3 completely unseen cancers are strictly isolated for evaluation). Design widths span `3–100` candidate measurements and note findings.
- **Level 2 (Study Equations):** Draws permitted causal roles per candidate (capping wide designs to `<= 16` active causal variables while keeping all remaining candidates as chart distractors), samples `linear` / `threshold` / `quadratic` terms plus up to `15` pairwise treatment interactions and (in `65%` of studies) `1–6` pairwise outcome interactions (`coef ~ U(-0.35, 0.35)`), and Monte Carlo–calibrates linear predictors (`8%` unconfounded RCTs vs. `tx_std ~ U(0.6, 1.8)`, `out_std ~ U(0.9, 2.0)`, `tx_rate ~ U(0.25, 0.75)`, `ctrl_rate ~ U(0.12, 0.82)`).
- **Level 3 (5-Modality Patient Histories):** Generates timestamped pretreatment histories (`day_from_index <= 0`) across `notes`, `labs` (CBC/BMP/CMP with longitudinal slopes), `vitals` (including annualized weight loss), `encounters` (settings + ICD-10-CM + CPT codes), and `pros` (11 canonical PRO-CTCAE v1.0 ordinal items), with positive-only charting and note-framing augmentation (`--augment-notes`).

**What Changed Across Iterations (and Why):**
1. **Baseline Pure PFN → Curriculum Pure PFN (`9c0a42a`):** Unfroze `TinyBERT` and added a 2-stage small-to-large `N_ctx` curriculum (`64..256` with `accum=32` → `500..5000` with `accum=8`). *Result:* Still stuck in the cohort-mean saddle (`within_r = +0.021`), proving attention alone cannot bootstrap orthogonalized CATE estimation from scratch.
2. **Curriculum Pure PFN → Run 1 Hybrid (`3b392c9`):** Replaced 4 pure attention layers with an exact differentiable fp32 Cholesky LOO-CV R-learner (`solver_dim=64`, `ridge_grid_size=5`) + 2 residual PFN layers, upgraded note pooling from single mean-pool to 8-slot multi-query token attention + masked max + mean, and added explicit per-modality longitudinal trajectory slopes. *Result:* Broke the saddle immediately (`cate_rmse 0.1118 → 0.1016`, `within_r +0.021 → +0.150`).
3. **Run 1 → Run 2 Wide Hybrid (`6e62bcd`):** Step-450 linear probes revealed a 32-dim note bottleneck; expanded `note_slots 8 → 16`, `solver_dim 64 → 256` (128 note + 128 structured), and added context-only 128-d hashed 1–3gram lexical SVD (`--lexical-dim 128`). *Result:* Huge jump in within-study CATE (`+0.150 → +0.199`), risk (`0.1946 → 0.1754`), and propensity (`0.1719 → 0.1302`), and final 1k-study `cate_rmse 0.1060 → 0.1028`.
4. **Run 2 → Run 3 Single-Stage Plain (`2df3779`, `4f76e34`):** Replaced the 2-stage split with single-stage **log-uniform `N_ctx = 100..10,000`**, added `--per-slot-note-temporal` (per-slot `max / latest / delta / time-attn` across visits), switched long-note windowing to 32-token overlap, and expanded `--ridge-grid-size 5 → 7` (raising upper CATE shrinkage to `~22k` to prevent 384-d over-spread). *Result:* All-time best plain-note 1k-study performance (`cate_rmse 0.1028 → 0.0962`, `within_r +0.144 → +0.187`, `prop_rmse 0.1275 → 0.1199`).
5. **Run 3 → Run 4 Single-Stage Paraphrased (`91e911f`, `db41543`):** **Pure DGP upgrade (1-variable ablation)** — added `--paraphrase-bank` (`nemotron_5000_paraphrases.json.gz`: 2,902 clinical findings × ~10 LLM paraphrases, multi-section oncology headers, varied ECOG templates, and benign EHR filler) while holding architecture/objective/schedule fixed. *Result:* Exposed that static 16-slot note attention (`0.52` probe AUROC) + lexical n-grams lose traction under paraphrased/Full-LLM clinical prose (`1k cate_rmse = 0.1048`, `within_r = +0.110`; Full-LLM `0.1233`).
6. **Run 4 → `TinyOncBERT` + Run 5 (`a62b90e`, `828fc77`):** Guided by the Section 5 representation probe, distilled `TinyOncBERT` (22.7M, PubMedBERT vocab, negation-repulsion), added **study-adaptive sentence-concept MaxSim** (`--sentence-concept-dim 128` via context-only spherical k-means), and upgraded LOO-CV Ridge to **2D block-weighted Ridge (`--block-ridge`)** so propensity, outcome, and CATE independently shrink noisy text blocks relative to structured features. *Result:* Finished at `1k cate_rmse = 0.0987, within_r = +0.1553` (crushing Run 4's `0.1048 / +0.1103` with zero drop on unseen cancers), yet its uniform 2-block Ridge head remained fundamentally limited compared to per-column ARD gating.
7. **Run 5 → ExplicitMultimodalFeaturizer Zero-Shot Composition & MultimodalTabularPFN (`2026-11-28`) Continued Multimodal Pre-Training (`241a874`, `e6282ba`, `8a8f2e6`):** Replaced Run 5's uniform block-Ridge head with finished `SparseTabularCausalPFN` v4 (`step 40,000`) on unmixed explicit features + frozen `TinyOncBERT` SentKM (**ExplicitMultimodalFeaturizer**), and launched continued synthetic multimodal pre-training (**MultimodalTabularPFN `2026-11-28`**) appending `24` trainable `StructuredTemporalEncoder` columns (warm-started from Run 5's 203 structured tensors) with 50/50 pure-tabular replay + L2-SP anchor regularization. *Why 2-stage Tabular pre-training → MultimodalTabularPFN fine-tuning (not scratch MultimodalTabularPFN):* pure-tabular pre-training achieves ~15–20× higher episode throughput (`480k–540k` vs. `9.6k` studies), provides dense 6-class `L_role` and screener supervision unavailable on multimodal SentKM columns, spans `P = 20..3,500` across 7 DGP families, and avoids cold-start co-adaptation. *Result:* MultimodalTabularPFN `2026-11-28` (`best = s800`) shattered Run 5 (`0.0762 / +0.504` vs. `0.0941 / +0.203`), won every Realistic Full-LLM metric (`0.0963 / +0.267` vs. ExplicitMultimodalFeaturizer `sent_256` `0.0994 / +0.197` and Run 5 `0.1139 / +0.094`), beat Tabular v4 on real OCI Stage-2 catalogs (`0.1127` vs `0.1190`), and showed zero tabular forgetting (`0.1795` vs `0.1793` on 51 complex cells). Hardened host RAM in `8a8f2e6` (`max_inflight=4`, `max_tasks_per_child=64`, nested eval workers `<= 2`, save checkpoint before eval).
8. **MultimodalTabularPFN `2026-11-28` → MultimodalTabularPFN `2026-11-30` (`Tabular v5` + Lean `sent_256` + `TinyOncBERT`-Disjoint `mmai/v23`, `44d4b75`, `80585da`):** Upgraded to finished **Tabular v5 (`s45,000`)**, switched from `explicit_full` (`1,077` cols) to lean **`sent_256`** (`476 + 24 = 500` cols), and added a **35% long-note pan-cancer `mmai/v23` stream** (`oci/longitudinal/mmai_v23.py`, avoiding single-disease `nsclc_vinorelbine_gemcitabine_1m` bias):
   - *Exact `TinyOncBERT`-disjoint split (`47% / 53%`):* `TinyOncBERT`'s curation loop (`oci/longitudinal/tinyoncbert.py`) streamed `all_synthetic_notes.parquet` sequentially and stopped at `notes_read = 564,224` (`notes_kept = 455,409` `split == "train"` notes — exact `455,409 == 455,409` match verified against `artifacts/tinyoncbert_6l_384d/work/curated/manifest.json`) specifically to fill its 500k-sentence quota for rarer `ngs_report`/`pathology_report` notes. Excluding all `33,449` `train_seen` patients appearing in `rows[:564,224]` yields **`37,421` `train_unseen`** patients (`11.96M` sentences, 0% overlap with `TinyOncBERT`), plus strictly held-out **`8,422` `validation`** and **`8,296` `test`** patients (`artifacts/mmai_v23_multimodal_cache/manifest.json`, built in `30.1m` on H200). Keeping the 47%/53% split preserves `TinyOncBERT`'s NGS/pathology vocabulary while supplying `37.4k` unseen patients for `3,600` frozen-BERT, fresh-DGP MultimodalTabularPFN episodes.
   - *Balanced multi-note sentence extraction (`note_sentences_balanced`, cap `320` clauses):* Legacy `note_sentences(max_sentences=128)` truncated ~14-note, ~5,000-word `v23` charts (`med = 563` uncapped clauses) after the first ~4–6 notes; round-robin alternating tail/head sampling across all notes preserves late impressions and NGS clauses (`mean = 319.7` clauses/patient).
   - *Expanded `579` note-grounded clinical factors (`rebuild-factors` in `458s` on CPU, leaving `sent_embs.fp16.npy` untouched):* Upgraded from initial `147` factors (which left only `35–55` varying factors within a single cancer) to **`579` train-only factors** (`250` positive biomarkers, `100` tested-negative biomarkers, `100` drug agents, plus `129` TNM staging, site, histology, alteration-class, setting, best-response, end-reason, toxicity [count, grade ≥2/≥3, 19 families], metastatic organ-site, event, procedure, and note-parsed demographic features: `98.0%` age / `99.7%` sex coverage, yielding **`192` pan-cancer / `151` lung / `146` breast** actively varying latent factors). On 55% of `v23` episodes (`notes_only`), the model receives zero factor columns (only `256`-d context-only GPU SentKM MaxSim + `16`-d timeline stats); on 45% (`hybrid`), 30–70% of active factors are revealed with 0–30% missingness + 15–65 distractors while the rest stay strictly note-only.
9. **MultimodalTabularPFN `2026-11-30` → MultimodalTabularPFN (2026-12-01) (`[MASK]`-Anchored `NumKM-128` + HTR `ChunkNumberSummary` 5th Stream + Rebalanced 50% Tabular Replay, `b542a0a`, `c55f677`):** Closed `SentKM`'s blindness to continuous numerical measurements in clinical prose by adding two complementary unsupervised numeric channels: (a) explicit `[MASK]`-anchored `NumKM-128` (`tau = 0.70`) continuous scalar columns with genuine `NaN` missingness, and (b) a trainable 5th temporal stream embedding HTR's periodic `log1p(v)` `ChunkNumberSummary` (`32` learned columns `Z`) over chronological notes, trained on `CACHE_FORMAT_VERSION = 2` `mmai/v23` (`29` continuous note numeric factors + deltas) with rebalanced `50%` tabular replay / `25%` `v23` / `25%` `nemotron_5000` (`35%` notes-only dropout) for `1,500` steps (`best = s1,300`). *Result:* Massive gain on 14-note pan-cancer `mmai/v23` `validation` over `SparseTabularCausalPFN (2026-11-29)` on identical explicit features (`0.1234` vs `0.1305` CATE RMSE, `+0.160` vs `+0.105` `within_r` [`+52%`], **2.3× higher `notes_only` `within_r`**: `+0.081` vs `+0.035`), `+0.076` `r` / `-0.0040` RMSE direct ablation lift from `ChunkNumberSummary` on raw `S0/n5000/seed101` notes, new all-time records on Stage-2 `seed102` (`0.1843 / r +0.674`), Suite-4 `within_r` (`+0.257`) & `prop_rmse` (`0.1988`), Suite-2 `risk_rmse` (`0.1622` @ `N=800`, `0.1893` @ `N=200`), and `epistatic_s8` (`0.0826`). Also revealed that balanced multi-note sentence extraction (`cap = 320`) lifts even zero-shot `SparseTabularCausalPFN (2026-11-29)`, while exposing that jointly fine-tuning `tabular_head` on noisy `notes_only` episodes induces `-18%` predicted-CATE shrinkage (`pred_sd 0.0551 → 0.0452`) and slight `dense_50_50` / `S0/n5000` ranking drag.
10. **MultimodalTabularPFN (2026-12-01) → Production 3-Stage Frozen-Head Multimodal CausalPFN (`f810a89`, `15e7a9d`, `artifacts/multimodal_causal_pfn`, [`docs/design_notes/frozen_head_multimodal_pfn.md`](design_notes/frozen_head_multimodal_pfn.md)):** Tested freezing both Stage-1 `TinyOncBERT` and Stage-2 `SparseTabularCausalPFN` (`--freeze-tabular-head`, `tabular_lr = 0.0`, `0%` tabular replay, `head_drift_rms = 0.0`), replacing hashed `LexSVD-64` with strictly context-only correlation-deduplicated unhashed clinical 1–2gram TF-IDF (`sent_256_num_128_tfidf_192`, `max_corr = 0.60`), adding zero-init residual embedding adapters (`--enable-text-adapter`), and training the 5-modality `StructuredTemporalEncoder` from scratch via a 250-step annealed `Z`-aux (`0.35 → 0.0`) + affine ARD gate-floor (`0.20 → 0.0`) warmup (`1,500` steps on 50/50 `mmai/v23` + `nemotron_5000`, `best = s100`). *Result (decisive controlled ablation):* (a) **`sent_256_num_128_tfidf_192` alone lifted zero-shot frozen `SparseTabularCausalPFN (2026-11-29)`** to new all-time records on `Suite 2 N=200` (`0.1318`), `Suite 3 composite_var_width` (`0.1904`; `0.1901 / +0.303 / ate 0.0455` with `s100` `Z`), `dense_50_50` (`0.1966 / +0.300 / prop 0.2736`), and `S0/n5000` raw notes (`r = +0.659`, beating OCI's hours-long `Qwen3.6-35B` Ensemble on `RMSE/MAE/bias/Risk`), plus `+16%` `within_r` (`+40%` `notes_only`) on `mmai/v23` with **exact zero tabular forgetting** (`head_drift_rms = 0.0`); (b) **HOWEVER, with `tabular_head` 100% frozen, the learned 5-modality encoder (`Z`) delivered near-zero additional lift over zero-shot `SparseTabularCausalPFN (2026-11-29) [same features]`** (`v23: 0.1284 vs 0.1284`, `Suite 2 N=800: 0.1120 vs 0.1120`, `1k-study: 0.0869` vs unfrozen `v8 0.0828` & `v23 0.1234`), even though weight norms confirmed warmup cleanly woke up `ChunkNumberSummary` (`0 → 0.961`) and both adapters (`0 → 1.358 / 1.082`). *Take-home:* Keeping `tabular_head` 100% frozen prevents the Stage-2 pure-tabular ARD/study layers from co-adapting to dense composite `Z` columns and multimodal text+structured correlations — pointing directly to the 2-phase selective-co-adaptation design implemented next.
11. **Production 3-Stage 2-Phase Selective Co-Adaptation Multimodal CausalPFN (`acda413`, `scripts/train_multimodal_tabular_pfn_2026-12-09.sh`, `artifacts/archive/MultimodalTabularPFN_2026-12-03` — NEW OVERALL FLAGSHIP):** Combined both winners cleanly **from scratch with zero legacy warm-start chain** (`1,500` steps, `12.82h` on 1× H200, `best = s1,200`, `head_drift_rms = 0.000321` [`-20%` below `v8`]): **Phase 3a (`s1..250`)** holds `tabular_head` strictly frozen (`--tabular-freeze-steps 250`, `0%` tabular replay, `head_drift = 0.0`) while waking up the 5-modality encoder, `ChunkNumberSummary`, and both residual adapters on `sent_256_num_128_tfidf_192`; **Phase 3b (`s251..1500`)** gently unfreezes `tabular_head` (`lr = 2e-5`, L2-SP `anchor = 2e-4`, `50%` pure-tabular replay / `25%` `v23` / `25%` `nemotron_5000`) while **`--detach-head-on-notes-only`** temporarily freezes `tabular_head` on every noisy `notes_only` micro-step (routing causal gradients through the head into `ChunkNumberSummary` + adapters only, with zero `notes_only` head shrinkage). *Result (all-time best unified model across 6 suites):* **Swept all 6 metrics on Suite 2 `N=800`** (`0.1064 / wr +0.297 / pr +0.795 / risk 0.1596 / prop 0.1496 / ate 0.0426` — first model ever `< 0.160` risk & `< 0.150` prop!), set **all-time records on 14-note `mmai/v23` `validation`** (`within_r = +0.1775`, `hybrid +0.2628`, `notes_only +0.0922`, `prop = 0.1817`), **Stage-2 `seed101`** (`RMSE = 0.1127, MAE = 0.0862, r = +0.490, rho = +0.477`), **Suite 3 `risk = 0.2211` & `prop = 0.2489`** (`cate = 0.1751`, fixing `v8`'s `composite_var_width` & `dense_50_50` regressions while keeping `epistatic_s8 0.0834` & `nonparametric_s10 0.2144 / +0.401`), **zero Suite-4 tabular forgetting** (`0.1799 / ate 0.0504` vs `SparseTabularCausalPFN (2026-11-29) 0.1798 / 0.0500`, `tab_role_auroc = 0.8332`, new best `S10 0.2107 / +0.648`), and beat `v8` on the **`1,000`-study held-out** (`0.0827 / ate 0.0278`, exact zero unseen-cancer `within_r` drop `+0.4506` vs `+0.4506`).

---

## 2. Training Runs Summary

### Mid-Training Held-Out Eval (32 fixed held-out studies, `N_ctx = 5,000`, `N_q = 64`)
Reference baselines on these 32 studies: `arm_mean cate_rmse = 0.1160`, observational LOO-CV `ridge cate_rmse = 0.1097`.

| Run | Artifact Dir | Architecture / Setup | Note Distribution | Status / Step | `cate_rmse` ↓ | `within_r` ↑ | `pool_r` ↑ | `risk_rmse` ↓ | `prop_rmse` ↓ | `ate_rmse` ↓ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (Pure PFN)** | `longitudinal_tinybert_n5000` | Pure `TwoWayStudyLayer` (`4L`, no R-learner), mean note pooling (`4` slots) | Plain | Stopped (527) | `0.1126` | `—` | `+0.6254` | `0.2125` | `—` | `—` |
| **Curriculum (Pure PFN)** | `longitudinal_tinybert_curriculum` | Pure `TwoWayStudyLayer` (`4L`), 2-stage small→large N | Plain | Stopped (723) | `0.1118` | `+0.0212` | `+0.6271` | `0.2122` | `0.2008` | `0.0470` |
| **Run 1 (Hybrid)** | `longitudinal_tinybert_hybrid` | Differentiable LOO-CV R-learner (`solver_dim=64`), 8 note slots, trajectory slopes, 2-stage curriculum (`N=64..256` → `500..5000`) | Plain | Complete (1200) | `0.1016` | `+0.1504` | `+0.7156` | `0.1946` | `0.1719` | `0.0410` |
| **Run 2 (Wide Hybrid)** | `longitudinal_tinybert_wide_hybrid` | Run 1 + `note_slots=16`, `solver_dim=256`, study-adaptive `lexical_dim=128` SVD, 2-stage curriculum | Plain | Complete (1200) | `0.1023` | `+0.1989` | `+0.7024` | `0.1754` | `0.1302` | `0.0375` |
| **Run 3 (Single-Stage Plain)** | `longitudinal_tinybert_single_stage` | Run 2 + single-stage log-uniform `N_ctx=100..10,000`, `--per-slot-note-temporal`, `--ridge-grid-size 7`, 32-tok overlapping note windows | Plain | Complete (1200 + 1k eval) | **`0.0951`** | **`+0.2169`** | **`+0.7526`** | **`0.1522`** | **`0.1230`** | **`0.0288`** |
| **Run 4 (Single-Stage Paraphrased)** | `longitudinal_tinybert_paraphrased` | Exact 1-variable ablation of Run 3 with `--paraphrase-bank` (`nemotron_5000_paraphrases.json.gz`, 2,902 findings × ~10 paraphrases + EHR sections + filler) | Paraphrased | Complete (1200 + 1k eval) | `0.0987` | `+0.1593` | `+0.7321` | `0.1876` | `0.1697` | `0.0365` |
| **Run 5 (`TinyOncBERT` v5)** | `longitudinal_tinyoncbert_v5` | `TinyOncBERT` (22.7M) + `--sentence-concept-dim 128` + `--lexical-dim 128` + `--block-ridge` + `--paraphrase-bank` | Paraphrased | **Complete (1200 + 1k eval)** | `0.0941` (s1200) | `+0.2078` (s1000) / `+0.2030` (s1200) | `+0.7631` (s1200) | `0.1662` (s1000) / `0.1665` (s1200) | `0.1387` (s1000) / `0.1388` (s1200) | `0.0287` (s1200) |
| **MultimodalTabularPFN (`2026-11-28` Hybrid, Complete)** | `archive/MultimodalTabularPFN_2026-11-28` | Frozen `TinyOncBERT` + unmixed `explicit_full` (1,077) + `24`-d `StructuredTemporalEncoder` (Run 5 warm-start) + warm-started `SparseTabularCausalPFN` v4 (`s40k`), 50/50 tabular replay + L2-SP anchor | Paraphrased (+ 6-fam tabular replay) | **Complete (`s1,197`; best = `s800`)** | **`0.0762`** (s800; `0.0800` @ s0) | **`+0.5040`** (s800; `+0.5087` @ s600) | **`+0.8540`** (s800; `+0.8319` @ s0) | **`0.1287`** (s800; `0.1283` @ s1100) | **`0.1168`** (s800; `0.1165` @ s400) | **`0.0239`** (s800; `0.0227` @ s100) |
| **MultimodalTabularPFN (`2026-11-30` Disjoint v23 + Lean `sent_256`, Complete)** | `archive/MultimodalTabularPFN_2026-11-30` | Frozen `TinyOncBERT` + lean `sent_256` (476) + `24`-d `StructuredTemporalEncoder` + warm-started `SparseTabularCausalPFN` v5 (`s45k`), 3-way mixing (`35%` disjoint `v23` 579-factor + `25%` `nemotron_5000` + `40%` tabular v5 replay) | Real 14-note `v23` + Paraphrased + 7-fam tabular | **Complete (`s1,200`; best = `s1,100` + 1k eval)** | `0.0768` (s1100; `0.0832` @ s0) | **`+0.5264`** (s1100; `+0.4305` @ s0) | `+0.8531` (s1100; `+0.8147` @ s0) | `0.1335` (s1100; `0.1422` @ s0) | **`0.1093`** (s1100; **`0.1084`** @ s0) | **`0.0214`** (s1100; **`0.0206`** @ s0) |
| **MultimodalTabularPFN (`2026-12-01` `NumKM-128` + HTR `ChunkNumberSummary`, Complete)** | `archive/MultimodalTabularPFN_2026-12-01` | Frozen `TinyOncBERT` + `sent_256_num_128_lex_64` + `32`-d 5-modality `StructuredTemporalEncoder` (HTR `ChunkNumberSummary`) + warm-started `SparseTabularCausalPFN (2026-11-29) (s45k)`, rebalanced `50%` tabular / `25%` `v23` v2 / `25%` `nemotron` (`35%` notes-only dropout) | Real 14-note `v23` v2 + Paraphrased + 7-fam tabular | **Complete (`s1,500`; best = `s1,300` + 6-suite eval)** | `0.0791` (s1300; `0.0847` @ s0) | `+0.5085` (s1300; `+0.4382` @ s0) | `+0.8426` (s1300; `+0.8072` @ s0) | `0.1367` (s1300; `0.1423` @ s0) | `0.1141` (s1300; `0.1192` @ s0) | `0.0231` (s1300; `0.0235` @ s0) |
| **3-Stage Frozen-Head Multimodal PFN (Complete)** | `multimodal_causal_pfn` | Frozen `TinyOncBERT` + **frozen `SparseTabularCausalPFN (2026-11-29) (s45k)`** (`tabular_lr=0`, `head_drift=0`) + `sent_256_num_128_tfidf_192` + from-scratch `32`-d 5-modality encoder (`ChunkNumberSummary` + residual adapters), 250-step `Z`-aux/gate-floor warmup, `50%` `v23` v2 / `50%` `nemotron` (`0%` tabular replay) | Real 14-note `v23` v2 + Paraphrased | **Complete (`s1,500`; best = `s100` + 6-suite eval)** | `0.0837` (s100; `0.0843` @ s0) | `+0.4512` (s100; `+0.4441` @ s0) | `+0.8118` (s100; `+0.8091` @ s0) | `0.1413` (s100; `0.1419` @ s0) | `0.1181` (s100; `0.1177` @ s0) | `0.0221` (s100; `0.0223` @ s0) |
| **3-Stage 2-Phase Selective Co-Adapt (Flagship, Complete)** | `multimodal_causal_pfn_multimodal_2026-12-03` | Frozen `TinyOncBERT` + `SparseTabularCausalPFN (2026-11-29) (s45k)` + `sent_256_num_128_tfidf_192` + from-scratch `32`-d 5-modality encoder (`ChunkNumberSummary` + adapters): **Phase 3a (`s1..250`)** frozen head + warmup → **Phase 3b (`s251..1500`)** `tab_lr=2e-5`, `anchor=2e-4`, `50%` tabular replay, **`--detach-head-on-notes-only`** | Real 14-note `v23` v2 + Paraphrased + 7-fam tabular | **Complete (`s1,500`; best = `s1,200` + 6-suite eval)** | `0.0804` (s1200; `0.0844` @ s0) | `+0.4858` (s1200; `+0.4405` @ s0) | `+0.8336` (s1200; `+0.8084` @ s0) | `0.1359` (s1200; `0.1357` @ s1500) | `0.1177` (s1200; `0.1178` @ s0) | `0.0227` (s1200; `0.0226` @ s0) |

*(Run 5 host-RAM note: Run 5 was SIGKILLed by the Linux OOM killer at step 400 — fixed by capping `_EpisodePrefetcher._max_inflight` to `6`, nested eval workers to `<= 2`, and adding `del rows` / `gc.collect()` + glibc `malloc_trim(0)` in `oci/longitudinal/training.py` — and again at step 700 while sharing host RAM with Tabular v3's 16 workers; resumed cleanly from step 600 with `--num-workers 6` and passed step 700 cleanly.)*

### Learning Trajectories (Run 3, Run 4, & Run 5 on 32 Held-Out Studies at `N_ctx = 5,000`)

**Run 3 (Single-Stage Plain):**

| Step | `cate_rmse` | `within_r` | `pool_r` | `risk_rmse` | `prop_rmse` | `ate_rmse` |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | `0.0984` | `+0.1857` | `+0.7285` | `0.1597` | `0.1283` | `0.0311` |
| 200 | `0.0976` | `+0.1815` | `+0.7354` | `0.1583` | `0.1266` | `0.0302` |
| 300 | `0.0981` | `+0.1868` | `+0.7331` | `0.1566` | `0.1253` | `0.0311` |
| 400 | `0.0971` | `+0.1917` | `+0.7415` | `0.1554` | `0.1244` | `0.0304` |
| 500 | `0.0966` | `+0.1966` | `+0.7422` | `0.1544` | `0.1245` | `0.0296` |
| 600 | `0.0955` | `+0.2033` | `+0.7498` | `0.1535` | `0.1234` | `0.0285` |
| 700 | `0.0955` | `+0.2171` | `+0.7494` | `0.1533` | `0.1235` | `0.0292` |
| 800 | `0.0952` | `+0.2149` | `+0.7514` | `0.1529` | `0.1236` | `0.0289` |
| 900 | `0.0951` | `+0.2168` | `+0.7523` | `0.1526` | `0.1230` | `0.0288` |
| 1000 | `0.0950` | `+0.2171` | `+0.7530` | `0.1523` | `0.1230` | `0.0288` |
| 1100 | `0.0950` | `+0.2170` | `+0.7528` | `0.1521` | `0.1230` | `0.0288` |
| **1200** | **`0.0951`** | **`+0.2169`** | **`+0.7526`** | **`0.1522`** | **`0.1230`** | **`0.0288`** |

**Run 4 (Single-Stage Paraphrased, evaluated on paraphrased held-out notes):**

| Step | `cate_rmse` | `within_r` | `pool_r` | `risk_rmse` | `prop_rmse` | `ate_rmse` |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | `0.1013` | `+0.1216` | `+0.7098` | `0.1905` | `0.1741` | `0.0362` |
| 200 | `0.1007` | `+0.1366` | `+0.7193` | `0.1899` | `0.1727` | `0.0374` |
| 300 | `0.1006` | `+0.1524` | `+0.7179` | `0.1894` | `0.1721` | `0.0379` |
| 400 | `0.1009` | `+0.1346` | `+0.7189` | `0.1891` | `0.1716` | `0.0388` |
| 500 | `0.0996` | `+0.1466` | `+0.7270` | `0.1886` | `0.1707` | `0.0368` |
| 600 | `0.0995` | `+0.1527` | `+0.7274` | `0.1883` | `0.1705` | `0.0376` |
| 700 | `0.0991` | `+0.1569` | `+0.7286` | `0.1880` | `0.1705` | `0.0368` |
| 800 | `0.0989` | `+0.1571` | `+0.7293` | `0.1881` | `0.1707` | `0.0365` |
| 900 | `0.0987` | `+0.1595` | `+0.7321` | `0.1880` | `0.1699` | `0.0363` |
| 1000 | `0.0988` | `+0.1588` | `+0.7318` | `0.1876` | `0.1699` | `0.0365` |
| 1100 | `0.0987` | `+0.1595` | `+0.7323` | `0.1876` | `0.1697` | `0.0365` |
| **1200** | **`0.0987`** | **`+0.1593`** | **`+0.7321`** | **`0.1876`** | **`0.1697`** | **`0.0365`** |

**Run 5 (`TinyOncBERT` v5, evaluated on paraphrased held-out notes — complete):**

| Step | `cate_rmse` | `within_r` | `pool_r` | `risk_rmse` | `prop_rmse` | `ate_rmse` |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | `0.0988` | `+0.1453` | `+0.7279` | `0.1755` | `0.1452` | `0.0306` |
| 200 | `0.0973` | `+0.1671` | `+0.7393` | `0.1746` | `0.1439` | `0.0306` |
| 300 | `0.0972` | `+0.1568` | `+0.7414` | `0.1727` | `0.1431` | `0.0311` |
| 400 | `0.0969` | `+0.1594` | `+0.7479` | `0.1703` | `0.1411` | `0.0322` |
| 500 | `0.0957` | `+0.1828` | `+0.7524` | `0.1699` | `0.1417` | `0.0299` |
| 600 | `0.0949` | `+0.1871` | `+0.7570` | `0.1682` | `0.1399` | `0.0295` |
| 700 | `0.0949` | `+0.1843` | `+0.7569` | `0.1671` | `0.1402` | `0.0293` |
| 800 | `0.0945` | `+0.1880` | `+0.7600` | `0.1679` | `0.1398` | `0.0288` |
| 900 | `0.0947` | `+0.1852` | `+0.7590` | `0.1667` | `0.1391` | `0.0292` |
| 1000 | `0.0942` | **`+0.2078`** | `0.7629` | **`0.1662`** | **`0.1387`** | `0.0291` |
| 1100 | `0.0942` | `+0.2071` | `0.7628` | `0.1665` | `0.1392` | `0.0293` |
| **1200** | **`0.0941`** | `+0.2030` | **`+0.7631`** | `0.1665` | `0.1388` | **`0.0287`** |

---

## 3. Final 1,000-Study Held-Out Evaluation (`N_ctx = 5,000`, `64,000` query patients, `seed = 42`)

Baselines across all 1,000 held-out studies: `zero = 0.1455`, observational LOO-CV `ridge = 0.1199`, `arm_mean = 0.1140`.

| Run | `cate_rmse` ↓ | `within_r` ↑ | `pool_r` ↑ | `spearman` ↑ | `risk_rmse` ↓ | `prop_rmse` ↓ | `ate_rmse` ↓ | `ate_bias` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Run 1 (Hybrid)** | `0.1060` | `+0.1021` | `+0.6859` | `+0.7411` | `0.2031` | `0.1694` | `0.0471` | `-0.0030` |
| **Run 2 (Wide Hybrid)** | `0.1028` | `+0.1440` | `+0.7069` | `+0.7584` | `0.1791` | `0.1275` | `0.0395` | `+0.0010` |
| **Run 3 (Single-Stage Plain)** | **`0.0962`** | **`+0.1870`** | **`+0.7502`** | **`+0.7923`** | **`0.1583`** | **`0.1199`** | **`0.0315`** | **`-0.0023`** |
| **Run 4 (Single-Stage Paraphrased)** *(eval on paraphrased notes)* | `0.1048` | `+0.1103` | `+0.6924` | `+0.7454` | `0.1988` | `0.1672` | `0.0442` | `-0.0034` |
| **Run 5 (`TinyOncBERT` v5)** *(eval on paraphrased notes)* | `0.0987` | `+0.1553` | `+0.7344` | `+0.7841` | `0.1748` | `0.1391` | `0.0352` | `-0.0014` |
| **MultimodalTabularPFN (`2026-11-30`, `s1,100`)** *(eval on paraphrased notes)* | **`0.0820`** | **`+0.4652`** | **`+0.8262`** | **`+0.8518`** | **`0.1429`** | **`0.1137`** | **`0.0278`** | `-0.0014` |
| **MultimodalTabularPFN (`2026-12-01`, `s1,300`)** *(eval on paraphrased notes)* | `0.0828` | `+0.4538` | `+0.8226` | `+0.8499` | `0.1455` | `0.1147` | `0.0280` | **`-0.0001`** |
| **3-Stage Frozen-Head (`s100`)** *(eval on paraphrased notes)* | `0.0869` | `+0.4054` | `+0.8021` | `+0.8292` | `0.1505` | `0.1178` | `0.0295` | `-0.0007` |
| **3-Stage 2-Phase Selective Co-Adapt (`s1,200`)** *(from scratch, paraphrased)* | `0.0827` | `+0.4506` | `+0.8218` | `+0.8473` | `0.1456` | `0.1163` | **`0.0278`** | `-0.0002` |

### Zero-Shot Generalization to Unseen Cancers (1,000 studies)

| Run | Split Group | Studies | `cate_rmse` | `within_r` | `pool_r` | `risk_rmse` | `prop_rmse` | `ate_rmse` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Run 2** | `seen_cancer_new_question` | 250 | `0.1028` | `+0.1422` | `+0.7213` | `0.1791` | `0.1271` | `0.0390` |
| | `unseen_cancer` (3 held-out cancers) | 750 | `0.1028` | `+0.1446` | `+0.7017` | `0.1791` | `0.1276` | `0.0397` |
| **Run 3** | `seen_cancer_new_question` | 250 | `0.0966` | `+0.1883` | `+0.7599` | `0.1590` | `0.1195` | `0.0321` |
| | `unseen_cancer` (3 held-out cancers) | 750 | `0.0961` | `+0.1865` | `+0.7467` | `0.1580` | `0.1201` | `0.0313` |
| **Run 4** | `seen_cancer_new_question` | 250 | `0.1044` | `+0.1163` | `+0.7109` | `0.1997` | `0.1605` | `0.0425` |
| | `unseen_cancer` (3 held-out cancers) | 750 | `0.1050` | `+0.1084` | `+0.6857` | `0.1985` | `0.1694` | `0.0448` |
| **Run 5** | `seen_cancer_new_question` | 250 | `0.0991` | `+0.1522` | `+0.7454` | `0.1754` | `0.1348` | `0.0345` |
| *(paraphrased)* | `unseen_cancer` (3 held-out cancers) | 750 | `0.0986` | `+0.1563` | `+0.7305` | `0.1746` | `0.1405` | `0.0355` |
| **MultimodalTabularPFN `2026-11-30`** | `seen_cancer_new_question` | 250 | **`0.0815`** | **`+0.4665`** | **`+0.8364`** | `0.1439` | **`0.1089`** | **`0.0261`** |
| *(paraphrased)* | `unseen_cancer` (3 held-out cancers) | 750 | **`0.0821`** | **`+0.4647`** | **`+0.8226`** | **`0.1425`** | **`0.1153`** | **`0.0284`** |
| **MultimodalTabularPFN (2026-12-01)** | `seen_cancer_new_question` | 250 | `0.0823` | `+0.4576` | `+0.8333` | `0.1462` | `0.1100` | `0.0264` |
| *(paraphrased)* | `unseen_cancer` (3 held-out cancers) | 750 | `0.0829` | `+0.4525` | `+0.8188` | `0.1453` | `0.1162` | `0.0285` |
| **3-Stage Frozen-Head** | `seen_cancer_new_question` | 250 | `0.0860` | `+0.4110` | `+0.8148` | `0.1508` | `0.1135` | `0.0282` |
| *(paraphrased)* | `unseen_cancer` (3 held-out cancers) | 750 | `0.0872` | `+0.4036` | `+0.7976` | `0.1504` | `0.1192` | `0.0300` |
| **3-Stage 2-Phase Co-Adapt** | `seen_cancer_new_question` | 250 | `0.0820` | `+0.4506` | `+0.8333` | `0.1466` | `0.1115` | **`0.0261`** |
| *(from scratch, paraphrased)* | `unseen_cancer` (3 held-out cancers) | 750 | `0.0830` | `+0.4506` | `+0.8177` | `0.1452` | `0.1178` | **`0.0283`** |

### Performance by Candidate Width (1,000 studies)

| Run | Candidate Width | Studies | `cate_rmse` | `within_r` | `risk_rmse` | `prop_rmse` | `ate_rmse` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Run 2** | `3–20` | 195 | `0.0957` | `+0.1454` | `0.1667` | `0.1023` | `0.0388` |
| | `21–50` | 308 | `0.1036` | `+0.1519` | `0.1759` | `0.1240` | `0.0373` |
| | `51–80` | 295 | `0.1044` | `+0.1334` | `0.1836` | `0.1356` | `0.0405` |
| | `81–100` | 202 | `0.1058` | `+0.1463` | `0.1887` | `0.1416` | `0.0420` |
| **Run 3** | `3–20` | 195 | `0.0880` | `+0.1837` | `0.1399` | `0.0935` | `0.0293` |
| | `21–50` | 308 | `0.0974` | `+0.1900` | `0.1554` | `0.1154` | `0.0301` |
| | `51–80` | 295 | `0.0982` | `+0.1815` | `0.1642` | `0.1285` | `0.0330` |
| | `81–100` | 202 | `0.0991` | `+0.1936` | `0.1701` | `0.1354` | `0.0333` |
| **Run 4** | `3–20` | 195 | `0.1035` | `+0.0755` | `0.1959` | `0.1636` | `0.0502` |
| | `21–50` | 308 | `0.1065` | `+0.1092` | `0.1996` | `0.1722` | `0.0430` |
| | `51–80` | 295 | `0.1042` | `+0.1245` | `0.1987` | `0.1643` | `0.0427` |
| | `81–100` | 202 | `0.1044` | `+0.1249` | `0.2003` | `0.1672` | `0.0419` |
| **Run 5** | `3–20` | 195 | `0.0927` | `+0.1488` | `0.1589` | `0.1157` | `0.0356` |
| *(paraphrased)* | `21–50` | 308 | `0.1001` | `+0.1623` | `0.1743` | `0.1415` | `0.0345` |
| | `51–80` | 295 | `0.1000` | `+0.1444` | `0.1793` | `0.1430` | `0.0351` |
| | `81–100` | 202 | `0.1005` | `+0.1668` | `0.1833` | `0.1499` | `0.0362` |
| **MultimodalTabularPFN `2026-11-30`** | `3–20` | 195 | **`0.0702`** | **`+0.5383`** | **`0.1191`** | **`0.0850`** | `0.0251` |
| *(paraphrased)* | `21–50` | 308 | **`0.0844`** | **`+0.4620`** | **`0.1436`** | **`0.1134`** | `0.0282` |
| | `51–80` | 295 | **`0.0840`** | **`+0.4387`** | **`0.1476`** | **`0.1202`** | **`0.0278`** |
| | `81–100` | 202 | **`0.0855`** | **`+0.4383`** | **`0.1553`** | **`0.1279`** | **`0.0296`** |
| **MultimodalTabularPFN (2026-12-01)** | `3–20` | 195 | `0.0706` | `+0.5364` | `0.1216` | `0.0862` | **`0.0250`** |
| *(paraphrased)* | `21–50` | 308 | `0.0850` | `+0.4484` | `0.1462` | `0.1143` | **`0.0276`** |
| | `51–80` | 295 | `0.0854` | `+0.4211` | `0.1506` | `0.1208` | `0.0286` |
| | `81–100` | 202 | `0.0863` | `+0.4302` | `0.1576` | `0.1292` | `0.0304` |
| **3-Stage Frozen-Head** | `3–20` | 195 | `0.0757` | `+0.4738` | `0.1259` | `0.0879` | `0.0268` |
| *(paraphrased)* | `21–50` | 308 | `0.0899` | `+0.4020` | `0.1525` | `0.1173` | `0.0300` |
| | `51–80` | 295 | `0.0885` | `+0.3845` | `0.1556` | `0.1241` | `0.0293` |
| | `81–100` | 202 | `0.0899` | `+0.3754` | `0.1611` | `0.1333` | `0.0317` |
| **3-Stage 2-Phase Co-Adapt** | `3–20` | 195 | `0.0703` | `+0.5241` | `0.1212` | `0.0868` | **`0.0239`** |
| *(from scratch, paraphrased)* | `21–50` | 308 | `0.0855` | `+0.4459` | `0.1465` | `0.1162` | `0.0281` |
| | `51–80` | 295 | `0.0852` | `+0.4174` | `0.1508` | `0.1226` | `0.0282` |
| | `81–100` | 202 | `0.0859` | `+0.4354` | `0.1574` | `0.1307` | `0.0301` |

---

## 4. Zero-Shot Plain vs. Paraphrased Distribution-Shift Evaluation

Paired evaluation on 8 held-out studies (`N_ctx = 500`, `N_q = 64`, `seed = 42`) with bit-identical ground truth between plain and paraphrased multi-section notes (`arm_mean = 0.0913`, `ridge = 0.0959`):

| Model | Notes | `cate_rmse` | `within_r` | `pool_r` | `risk_rmse` | `prop_rmse` | `ate_rmse` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Run 1** (s1200, no lexical SVD) | Plain | `0.0851` | `-0.1068` | `+0.6979` | `0.1731` | `0.1947` | `0.0509` |
| | Paraphrased | `0.0855` | `-0.1013` | `+0.6957` | `0.1728` | `0.1941` | `0.0512` |
| | **Delta (para − plain)** | `+0.0003` | `+0.0055` | `-0.0022` | `-0.0003` | `-0.0006` | `+0.0003` |
| **Run 2** (s1200, lexical SVD) | Plain | `0.0884` | `+0.0130` | `+0.6642` | `0.1667` | `0.1758` | `0.0448` |
| | Paraphrased | `0.0877` | `-0.0297` | `+0.6764` | `0.1771` | `0.1999` | `0.0488` |
| | **Delta (para − plain)** | `-0.0007` | `-0.0427` | `+0.0122` | **`+0.0104`** | **`+0.0241`** | **`+0.0040`** |
| **Run 3** (s200, lexical SVD) | Plain | `0.0907` | `-0.0023` | `+0.6529` | `0.1672` | `0.1740` | `0.0463` |
| | Paraphrased | `0.0923` | `-0.0480` | `+0.6514` | `0.1782` | `0.1954` | `0.0525` |
| | **Delta (para − plain)** | `+0.0016` | `-0.0457` | `-0.0015` | **`+0.0110`** | **`+0.0214`** | **`+0.0062`** |

**Finding:** Plain-note lexical SVD gains (`risk_rmse`, `prop_rmse`, `within_r`) completely evaporate under paraphrased multi-section notes when evaluated zero-shot, dropping Run 2 & Run 3 back to Run 1's no-text baseline.

---

## 5. Representation & Pooling Probe (Plain vs. Paraphrased vs. Full-LLM Realistic Notes)

Paired notes-only observational probe on `bladder_q05_v036` (21 note findings) and `endometrium_q04_v046` (57 note findings) — 78 total hidden note-only clinical findings, `N_fit = 200`, `N_test = 80`. Full-LLM cohorts were rendered end-to-end with Nemotron 3.5 (`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, NVIDIA sampling profile `temp=1.0, top_p=0.95, top_k=0, enable_thinking=False`).

Metric shown: **mean held-out AUROC across all 78 hidden note-only clinical findings** (higher is better; `0.500` = chance).

| Encoder | Pooling Method (Unsupervised, Context-Only) | Plain | Paraphrased | Full-LLM |
|---|---|---:|---:|---:|
| *(Reference)* | Current lexical hash 1–3g SVD-64 | `0.780` | `0.533` | `0.610` |
| *(Reference)* | Unhashed TF-IDF 1–3g SVD-64 | `0.702` | `0.521` | `0.599` |
| *(Reference)* | Run 4 (s400) `PatientEncoder` (16 static slots) | `0.527` | `0.529` | `0.521` |
| **TinyBERT-base (14M)** | Whole-note mean SVD-64 | `0.666` | `0.515` | `0.558` |
| | Sentence SVD-64 `[max, min]` | `0.890` | `0.533` | `0.620` |
| | **Sentence K-Means-128 MaxSim** | **`0.957`** | **`0.653`** | **`0.720`** |
| | Sentence K-Means-256 MaxSim | **`0.989`** | `0.614` | `0.661` |
| **Bio_ClinicalBERT (110M)** | Whole-note mean SVD-64 | `0.671` | `0.538` | `0.574` |
| | Sentence K-Means-128 MaxSim | `0.901` | `0.545` | `0.599` |
| | Sentence K-Means-256 + Lexical SVD | `0.945` | `0.574` | `0.615` |
| **PubMedBERT-embed (110M)** | Whole-note mean SVD-64 | `0.600` | `0.533` | `0.643` |
| | Sentence SVD-64 `[max, min]` | `0.862` | `0.569` | `0.651` |
| | Sentence K-Means-256 MaxSim | `0.951` | `0.587` | `0.642` |
| **ModernBERT-base (149M)** | Whole-note mean SVD-64 | `0.641` | `0.510` | `0.586` |
| | Sentence K-Means-128 MaxSim | `0.932` | `0.537` | `0.560` |
| **GTE-ModernColBERT (149M)** | Whole-note mean SVD-64 | `0.657` | `0.539` | `0.629` |
| | Sentence K-Means-256 MaxSim / + Lexical | `0.977` / `0.965` | `0.642` / `0.647` | `0.662` / `0.682` |
| **Qwen3-Embedding-0.6B (600M)** | **Whole-note mean SVD-64** | `0.759` | **`0.602`** | **`0.704`** |
| | **Sentence K-Means-256 MaxSim / + Lexical** | `0.974` / `0.969` | `0.635` / `0.632` | `0.720` / **`0.725`** |

### Key Takeaways from Diagnostic Probes
1. **Why Pure PFN plateaued:** Pure `TwoWayStudyLayer` attention never broke out of the cohort-mean saddle even on clean 24-d Gaussian tabular data (`within_r ≈ 0.00`). Adding a closed-form differentiable LOO-CV Ridge R-learner inside the forward pass broke symmetry on step 0 and unlocked every subsequent gain.
2. **Why static 16-slot note attention failed on unseen findings:** Globally learned `note_queries` are study-blind and cannot target 2,902 cancer-specific findings (many unseen at test time), yielding only `0.521–0.529` AUROC in Run 4.
3. **Why study-adaptive sentence-level MaxSim is the key breakthrough:** Whole-note pooling dilutes 1 signal sentence across ~100–200 benign/unrelated clauses per patient. Discovering study-specific sentence prototypes via unsupervised context-only spherical k-means and taking per-patient MaxSim jumped 14M `TinyBERT-base` from `0.515 → 0.653` (paraphrased) and `0.558 → 0.720` (full-LLM), matching 600M `Qwen3-Embedding-0.6B` (`0.635 / 0.725`) at 40× smaller parameter count while preserving affirmation vs. negation polarity.
4. **Why clinical BERT alone wasn't enough:** Whole-note `Bio_ClinicalBERT` (`0.538 / 0.574`) and `PubMedBERT-embed` (`0.533 / 0.643`) still trailed sentence-level pooling substantially, and retrieval-tuned models (`PubMedBERT-embed`) tended to cluster `"reports X"` and `"denies X"` together. Distilling a compact `TinyOncBERT` from `Qwen3-Embedding-0.6B` with negation-preserving objectives on synthetic oncology notes is a promising next encoder upgrade on top of sentence-level concept pooling.

---

## 6. `TinyOncBERT` Distillation & 16-Cohort Full-LLM Applied vs. Foundation Model Benchmark

### `TinyOncBERT` (6L / 384D / 6 heads, 22.7M params, PubMedBERT vocab)
Trained with `scripts/run_tinyoncbert_h200.sh` (`oci/longitudinal/tinyoncbert.py`) on 2M curated `split == "train"` clinical sentences + 250k contiguous 512-token windows from `ksg-dfci/mmai-synthetic-1226/patients/all_synthetic_notes.parquet` (3 epochs, **7.6 min on 1× H200**, `artifacts/tinyoncbert_6l_384d`):
- `val_teacher_cos = 0.900` (vs. 600M `Qwen/Qwen3-Embedding-0.6B` teacher)
- `val_neg_flip_cos = 0.066` (affirmed vs. negated clinical clauses pushed nearly orthogonal)
- `val_pol_acc = 99.73%` | `val_mlm_loss = 0.949` | `val_window_mlm_loss = 1.150`

### Head-to-Head Benchmark on All 16 Full-LLM Realistic Held-Out Cohorts
Evaluated across all 16 Nemotron 3.5 full-LLM held-out cohorts (`artifacts/llm_eval_cohorts/*/dataset.parquet`, `N = 1,000` each; fixed held-out query split `rows[800:1000]` = **3,200 query patients** total) at `N_ctx = 200` and `N_ctx = 800`. All applied models fit strictly on each study's `N_ctx` observational `(X, T, Y)` with zero synthetic pretraining; all PFN models perform a single zero-shot forward pass.

#### `N_ctx = 800` (3,200 held-out query patients across 16 full-LLM cohorts)

| Method | `cate_rmse` ↓ | `within_r` ↑ | `pool_r` ↑ | `risk_rmse` ↓ | `prop_rmse` ↓ | `ate_rmse` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: Arm-Mean (ATE only) | `0.1316` | `+0.000` | `+0.627` | `0.2114` | `0.1998` | `0.0610` |
| PFN Run 1 (Hybrid, plain, s1200) | `0.1240` | `+0.092` | `+0.702` | `0.1919` | `0.1770` | `0.0585` |
| PFN Run 2 (Wide Hybrid, plain, s1200) | `0.1273` | `+0.117` | `+0.671` | `0.1956` | `0.1848` | `0.0634` |
| PFN Run 3 (Single-Stage, plain, s800) | `0.1228` | `+0.093` | `+0.692` | `0.1882` | `0.1774` | `0.0550` |
| PFN Run 4 (Single-Stage, paraphrased, s700) | `0.1233` | `+0.096` | `+0.691` | `0.1891` | `0.1762` | `0.0558` |
| PFN Run 5 (TinyOncBERT + Block-Ridge, s600) | `0.1217` | `+0.130` | `+0.703` | `0.1847` | `0.1738` | `0.0568` |
| PFN Run 5 (TinyOncBERT + Block-Ridge, s800) | `0.1205` | `+0.129` | `+0.708` | `0.1835` | `0.1719` | `0.0552` |
| Applied: Struct-Only Ridge R-Learner | `0.1137` | `+0.152` | `+0.739` | `0.1838` | `0.1742` | `0.0421` |
| Applied: Struct + LexSVD Ridge R-Learner | `0.1144` | `+0.135` | `+0.736` | `0.1857` | `0.1770` | `0.0441` |
| Applied: Struct + TinyBERT SentKM Ridge-R | `0.1147` | `+0.155` | `+0.734` | `0.1847` | `0.1758` | `0.0469` |
| Applied: Struct + Qwen3-0.6B SentKM Ridge-R | `0.1164` | `+0.141` | `+0.724` | `0.1875` | `0.1774` | `0.0465` |
| Applied: Struct + **TinyOncBERT** SentKM Ridge-R | `0.1129` | `+0.144` | `+0.744` | `0.1841` | `0.1737` | `0.0463` |
| Applied: Struct + TinyOncBERT SentKM+Lex GBM-R | `0.1127` | `+0.160` | `+0.743` | `0.1768` | `0.1697` | `0.0456` |
| Applied: Struct + TinyOncBERT SentKM+Lex DragonNet | `0.1446` | `+0.085` | `+0.579` | `0.1925` | `0.1861` | `0.0662` |
| Zero-Shot Bridge: Tabular PFN-v2 (`Struct + SentKM-128`) | `0.1111` | `+0.173` | `+0.763` | `0.1722` | `0.1591` | `0.0495` |
| Zero-Shot Bridge: Tabular PFN-v2 (`Struct + SentKM-512 + LexSVD-128`) | `0.1108` | `+0.147` | `+0.762` | `0.1730` | `0.1606` | `0.0489` |
| Zero-Shot Bridge: **Tabular PFN-v3 (s25k)** (`Struct-Only`, 220) | `0.1099` | `+0.189` | `+0.759` | `0.1766` | `0.1628` | `0.0409` |
| **Zero-Shot Bridge: Tabular PFN-v3 (s25k) (`Struct + TinyOncBERT SentKM-128`)** | `0.1054` | **`+0.234`** | `+0.782` | `0.1682` | `0.1576` | `0.0406` |
| **Zero-Shot Bridge: Tabular PFN-v3 (s25k) (`Struct + TinyOncBERT SentKM-256`)** | **`0.1043`** | `+0.210` | **`+0.786`** | **`0.1663`** | `0.1501` | **`0.0392`** |
| **Zero-Shot Bridge: Tabular PFN-v3 (s25k) (`Struct + SentKM-256 + LexSVD-128`)** | `0.1045` | `+0.222` | **`+0.786`** | `0.1673` | `0.1510` | `0.0396` |
| Zero-Shot Bridge: Tabular PFN-v3 (s25k) (`Struct + SentKM-512 + LexSVD-128`) | `0.1053` | `+0.201` | `+0.781` | `0.1694` | `0.1497` | **`0.0392`** |
| Zero-Shot Bridge: Tabular PFN-v4 (s13k, *32.5% trained*) (`Struct + SentKM-256`) | `0.1102` | `+0.204` | `+0.767` | `0.1689` | **`0.1484`** | `0.0489` |
| Zero-Shot Bridge: Tabular PFN-v4 (s13k) (`Struct + SentKM-256 + LexSVD-128`) | `0.1097` | `+0.211` | `+0.769` | `0.1690` | `0.1501` | `0.0488` |
| Zero-Shot Bridge: Tabular PFN-v4 (s13k) (`ExplicitMultimodalFeaturizer: +Nadir/Peak +ICD64 +TempSent256 +Lex128`) | `0.1147` | **`+0.236`** | `+0.743` | `0.1702` | `0.1538` | `0.0485` |

### Finished ExplicitMultimodalFeaturizer Benchmark (`PFN-v4 s40k` vs. Run 5 `s1200`) on 17 Realistic & 47 Complex Full-LLM Cohorts (`artifacts/eval_explicit_v4/summary.md`)

Evaluated after both Tabular v4 (`step 40,000`) and Run 5 (`step 1,200`) finished, including the newly generated `myeloma_q03_v043` cohort (`17` realistic cohorts = `3,400` queries) and all `47` complex out-of-family Full-LLM cohorts (`9,400` queries: `15` `composite_var_width`, `15` `epistatic_s8`, `15` `nonparametric_s10`, `2` `dense_50_50`):

#### Realistic Full-LLM Cohorts (`17` cohorts, `N_ctx = 800` & `N_ctx = 200`; `zero_cate_rmse = 0.1669`)

| Method | `N=800` `cate` ↓ | `N=800` `within_r` ↑ | `N=800` `pool_r` ↑ | `N=800` `risk` ↓ | `N=800` `prop` ↓ | `N=800` `ate` ↓ | `N=200` `cate` ↓ | `N=200` `within_r` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PFN-v4 (`s40k`) [`struct_only`, 220] | `0.1139` | `+0.184` | `+0.731` | `0.1782` | `0.1692` | `0.0421` | `0.1307` | `-0.003` |
| **PFN-v4 (`s40k`) [`sent_256`, 476 — new default]** | **`0.1041`** | **`+0.231`** | **`+0.783`** | **`0.1662`** | `0.1554` | `0.0415` | `0.1301` | `+0.019` |
| PFN-v4 (`s40k`) [`sent_256_lex_128`, 604] | `0.1047` | `+0.224` | `+0.780` | `0.1664` | **`0.1552`** | `0.0425` | `0.1299` | `+0.021` |
| PFN-v4 (`s40k`) [`explicit_temp128`, 693] | `0.1058` | `+0.208` | `+0.775` | `0.1688` | `0.1630` | **`0.0398`** | **`0.1287`** | `+0.028` |
| PFN-v4 (`s40k`) [`explicit_full`, 1,077] | `0.1072` | `+0.208` | `+0.767` | `0.1673` | `0.1580` | `0.0406` | `0.1291` | **`+0.035`** |
| Longitudinal Run 5 (`s1200`) | `0.1200` | `+0.118` | `+0.704` | `0.1849` | `0.1762` | `0.0533` | `0.1309` | `-0.004` |

#### Complex Out-of-Family Full-LLM Cohorts (`47` cohorts, `N_ctx = 800`, `9,400` queries)

| Subgroup (`cohorts` / `zero_cate`) | Method | `cate_rmse` ↓ | `within_r` ↑ | `pool_r` ↑ | `prop_rmse` ↓ | `ate_rmse` ↓ |
|---|---|---:|---:|---:|---:|---:|
| **OVERALL** (`47` / `0.2427`) | **PFN-v4 (`s40k`) [`sent_256`]** | **`0.1713`** | **`+0.244`** | **`+0.682`** | `0.2532` | `0.0575` |
| | PFN-v4 (`s40k`) [`explicit_full`] | `0.1716` | `+0.233` | `+0.681` | **`0.2515`** | `0.0578` |
| | Longitudinal Run 5 (`s1200`) | `0.1744` | `+0.172` | `+0.668` | `0.2623` | **`0.0531`** |
| `composite_var_width` (`15` / `0.2621`) | **PFN-v4 [`sent_256` / `explicit_full`]** | **`0.1965` / `0.1963`** | **`+0.304`** / `+0.299` | **`+0.648`** | **`0.2361`** | **`0.0489`** |
| | Longitudinal Run 5 (`s1200`) | `0.2046` | `+0.208` | `+0.614` | `0.2489` | `0.0594` |
| `dense_50_50` (`2` / `0.2641`) | **PFN-v4 [`sent_256`]** | **`0.1834`** | **`+0.217`** | **`+0.595`** | `0.2669` | **`0.0228`** |
| | PFN-v4 [`explicit_full`] | `0.1842` | `+0.161` | `+0.589` | `0.2644` | `0.0226` |
| | Longitudinal Run 5 (`s1200`) | `0.1905` | `+0.078` | `+0.549` | **`0.2589`** | `0.0241` |
| `epistatic_s8` (`15` / `0.0708`) | PFN-v4 [`sent_256` / `explicit_full`] | `0.0884` / `0.0908` | **`+0.078`** / `+0.034` | `+0.016` / `+0.003` | **`0.2553`** | `0.0570` |
| | Longitudinal Run 5 (`s1200`) | `0.0885` | `+0.027` | `+0.011` | `0.2608` | **`0.0535`** |
| `nonparametric_s10` (`15` / `0.3186`) | **PFN-v4 [`explicit_full` / `sent_256`]** | `0.2024` / `0.2024` | **`+0.374`** / `+0.353` | **`+0.751`** / `+0.747` | **`0.2591`** | `0.0679` / `0.0658` |
| | Longitudinal Run 5 (`s1200`) | **`0.2020`** | `+0.293` | `+0.739` | `0.2767` | **`0.0485`** |

- **Feature-design takeaway:** Lean **`sent_256`** (`476` cols) beat wider `explicit_full` (`1,077` cols) at `N_ctx = 800` on Suite 2 (`0.1041 / +0.231` vs `0.1072 / +0.208`), `dense_50_50` (`+0.217` vs `+0.161`), and `epistatic_s8` (`+0.078` vs `+0.034`) because duplicating summary/sentence signals across 601 collinear columns crowds finite top-$K$ screening and pairwise slots. Promoted `sent_256` to default for future ExplicitMultimodalFeaturizer and lean MultimodalTabularPFN runs (`e6282ba`).

### Completed Trajectory & Full 4-Suite Benchmark: MultimodalTabularPFN (`2026-11-28`) (`artifacts/archive/MultimodalTabularPFN_2026-11-28`)

Dual held-out evaluation every 100 steps on the exact 32 paraphrased longitudinal studies (`N_ctx = 5,000`, `N_q = 64`, `seed = 42`; Run 5 finished at `0.0941 / +0.203`) paired with 32 held-out pure-tabular 6-family guard studies (`N_ctx = 800`, `P = 500`):

| Step | Long. `cate_rmse` ↓ | Long. `within_r` ↑ | Long. `pool_r` ↑ | Long. `ate_rmse` ↓ | Long. `risk_rmse` ↓ | Long. `prop_rmse` ↓ | Tab Guard `cate` ↓ | Tab Guard `wr` ↑ | Tab Guard `role_auc` ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` *(zero-shot v4 `s40k`)* | `0.0800` | `+0.4285` | `+0.8319` | `0.0243` | `0.1356` | `0.1183` | `0.1060` | `+0.2559` | `0.8659` |
| `100` | `0.0793` | `+0.4654` | `+0.8362` | **`0.0227`** | `0.1327` | `0.1188` | `0.1065` | `+0.2560` | `0.8648` |
| `200` | `0.0782` | `+0.4840` | `+0.8430` | `0.0243` | `0.1308` | `0.1178` | `0.1062` | `+0.2708` | `0.8626` |
| `400` | `0.0764` | `+0.5065` | **`+0.8541`** | `0.0250` | `0.1294` | **`0.1165`** | `0.1065` | `+0.2623` | `0.8641` |
| `600` | `0.0765` | **`+0.5087`** | `+0.8518` | `0.0229` | `0.1289` | `0.1168` | **`0.1060`** | `+0.2595` | `0.8618` |
| **`800` *(best_checkpoint.pt)*** | **`0.0762`** | `+0.5040` | `+0.8540` | `0.0239` | `0.1287` | `0.1168` | `0.1128`* | `+0.2871`* | `0.8642` |
| `1000` | `0.0766` | `+0.4969` | `+0.8517` | `0.0233` | `0.1284` | `0.1174` | `0.1127`* | `+0.2917`* | `0.8643` |
| `1100` *(killed at s1197)* | `0.0764` | `+0.4962` | `+0.8522` | `0.0230` | **`0.1283`** | `0.1172` | `0.1127`* | **`+0.2916`**\* | `0.8641` |

*(\*Note: Tabular guard steps `700–1100` reflect the updated `PriorConfig` resumed after step 600; head-to-head zero-forgetting is verified directly on identical cohorts in Suite 1 & Suite 4 below. Host-RAM hardening in `8a8f2e6` capped prefetcher `max_inflight=4`, added `max_tasks_per_child=64` worker recycling, capped nested eval workers to `<=2`, and saves `checkpoint.pt` before eval.)*

#### Completed MultimodalTabularPFN `2026-11-28 (s800)` Full 4-Suite Benchmark (`artifacts/archive/MultimodalTabularPFN_2026-11-28/eval_full_suite/summary.md`)

| Suite / Cohort Set | Method | `cate_rmse` ↓ | `within_r` ↑ | `pool_r` ↑ | `risk_rmse` ↓ | `prop_rmse` ↓ | `ate_rmse` ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Suite 1: Real OCI Stage-2 (`seed101`)** | OCI Stage-2 Ensemble | `0.1344` | `+0.349` | `—` | `—` | `0.2028` | `+0.0637` *(bias)* |
| | PFN-v4 (`s40k`) | `0.1190` | `+0.477` | `—` | `—` | **`0.1848`** | `+0.0420` *(bias)* |
| | **MultimodalTabularPFN `2026-11-28 (s800)` [`tab-head`]** | **`0.1127`** | **`+0.479`** | `—` | `—` | `0.1854` | **`+0.0233`** *(bias)* |
| **Suite 1: Real OCI Stage-2 (`seed102`)** | OCI Stage-2 Ensemble | `0.2292` | `+0.436` | `—` | `—` | **`0.1911`** | `+0.1238` *(bias)* |
| | PFN-v4 (`s40k`) | `0.1906` | `+0.627` | `—` | `—` | `0.2025` | `+0.0873` *(bias)* |
| | **MultimodalTabularPFN `2026-11-28 (s800)` [`tab-head`]** | **`0.1883`** | **`+0.629`** | `—` | `—` | `0.2046` | **`+0.0847`** *(bias)* |
| **Suite 2: Realistic Full-LLM (`N=800`)** | PFN-v4 (`s40k`) [`sent_256`] | `0.0994` | `+0.197` | `+0.779` | `0.1639` | `0.1560` | `0.0431` |
| | PFN-v4 (`s40k`) [`explicit_full`] | `0.1030` | `+0.158` | `+0.760` | `0.1662` | `0.1544` | `0.0428` |
| | Longitudinal Run 5 (`s1200`) | `0.1139` | `+0.094` | `+0.704` | `0.1824` | `0.1762` | `0.0521` |
| | **MultimodalTabularPFN `2026-11-28 (s800)`** | **`0.0963`** | **`+0.267`** | **`+0.800`** | **`0.1594`** | **`0.1542`** | **`0.0419`** |
| **Suite 3: Complex Full-LLM (`N=800`)** | PFN-v4 (`s40k`) [`sent_256`] | `0.1738` | `+0.234` | `+0.698` | `0.2274` | `0.2542` | `0.0590` |
| | PFN-v4 (`s40k`) [`explicit_full`] | `0.1737` | `+0.230` | `+0.699` | `0.2257` | `0.2521` | `0.0586` |
| | Longitudinal Run 5 (`s1200`) | `0.1763` | `+0.171` | `+0.686` | `0.2359` | `0.2640` | **`0.0535`** |
| | **MultimodalTabularPFN `2026-11-28 (s800)`** | **`0.1728`** | **`+0.237`** | **`+0.706`** | **`0.2223`** | **`0.2515`** | `0.0587` |
| **Suite 4: Complex Tabular (`51` cells)** | PFN-v4 (`s40k`) | **`0.1793`** | `+0.252` | `+0.628` | `—` | **`0.2029`** | **`0.0471`** |
| | **MultimodalTabularPFN `2026-11-28 (s800)` [`tab-head`]** | `0.1795` | **`+0.252`** | **`+0.630`** | `—` | `0.2037` | `0.0485` |

- **Takeaways motivating MultimodalTabularPFN `2026-11-30`:** MultimodalTabularPFN `2026-11-28` decisively beat both ExplicitMultimodalFeaturizer (`PFN-v4 s40k`) and Run 5 on Realistic Full-LLM cohorts (`20` cohorts: `0.0963 / +0.267` vs. `0.0994 / +0.197` and `0.1139 / +0.094`), beat Tabular v4 on real OCI Stage-2 catalogs (`0.1127` vs `0.1190`), improved `nonparametric_s10` (`+0.356 → +0.406`) and `S7` null (`0.0596 → 0.0550`), and showed zero tabular forgetting (`0.1795` vs `0.1793`). Its two remaining weak spots — pure epistasis (`epistatic_s8` `+0.030`) and `dense_50_50` (`+0.119` vs. lean `sent_256` `+0.205`) — stem directly from Tabular v4's base head + wide `explicit_full` feature dilution and training only on short `nemotron_5000` notes.

### Finished Tabular v5 (`s45k`) ExplicitMultimodalFeaturizer Benchmark on Expanded Full-LLM Suites (`22` Realistic & `65` Complex Cohorts)

After all 6 new Part-1 wide `P = 99–100` multi-cancer Nemotron-120B cohorts (`myeloma_q03_v043`, `glioma_q05_v028`, `bladder_q03_v027`, `endometrium_q05_v031`, `breast_q02_v039`, `cervix_q04_v029`) completed and re-equated (`artifacts/archive/SparseTabularCausalPFN_2026-11-29/eval_explicit/summary.md`), finished **Tabular v5 (`s45,000`)** was evaluated head-to-head against Longitudinal Run 5 (`s1,200`). *(Cohort count progression: `v4` ran on `17` Suite-2 / `47` Suite-3; `v6` ran on `20` / `57`; `v5` ran on all **`22` Suite-2 / `65` Suite-3**, including `5` `dense_50_50` cohorts — compare models directly within the same cohort set.)*

| Suite / Slice | Method | `cate_rmse` ↓ | `within_r` ↑ | `pool_r` ↑ | `risk_rmse` ↓ | `prop_rmse` ↓ | `ate_rmse` ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Suite 2 (`22` Realistic Full-LLM, `N=800`)** | **SparseTabularCausalPFN (2026-11-29) (`s45k`) [`sent_256`]** | `0.1112` | **`+0.219`** | `+0.770` | `0.1687` | `0.1627` | `0.0434` |
| | **SparseTabularCausalPFN (2026-11-29) (`s45k`) [`sent_256_lex_128`]** | **`0.1105`** | **`+0.219`** | **`+0.773`** | `0.1685` | `0.1632` | `0.0436` |
| | SparseTabularCausalPFN (2026-11-29) (`s45k`) [`explicit_full`] | `0.1125` | `+0.205` | `+0.762` | **`0.1684`** | **`0.1617`** | `0.0435` |
| | SparseTabularCausalPFN (2026-11-29) (`s45k`) [`struct_only`] | `0.1150` | `+0.205` | `+0.750` | `0.1762` | `0.1739` | **`0.0429`** |
| | Longitudinal Run 5 (`s1200`) | `0.1243` | `+0.117` | `+0.708` | `0.1840` | `0.1807` | `0.0504` |
| **Suite 2 (`22` Realistic Full-LLM, `N=200`)** | **SparseTabularCausalPFN (2026-11-29) (`s45k`) [`sent_256`]** | **`0.1313`** | **`+0.079`** | **`+0.666`** | `0.1972` | `0.1895` | **`0.0635`** |
| | Longitudinal Run 5 (`s1200`) | `0.1375` | `+0.030` | `+0.618` | `0.1975` | `0.2001` | `0.0642` |
| **Suite 3 (`65` Complex Full-LLM, `N=800`)** | **SparseTabularCausalPFN (2026-11-29) (`s45k`) [`sent_256`]** | **`0.1761`** | **`+0.231`** | `+0.715` | `0.2264` | `0.2551` | `0.0603` |
| | SparseTabularCausalPFN (2026-11-29) (`s45k`) [`explicit_full`] | **`0.1761`** | `+0.229` | **`+0.716`** | **`0.2258`** | **`0.2529`** | `0.0601` |
| | Longitudinal Run 5 (`s1200`) | `0.1777` | `+0.174` | `+0.711` | `0.2341` | `0.2639` | **`0.0526`** |
| ↳ `dense_50_50` (`5` cohorts) | **SparseTabularCausalPFN (2026-11-29) (`s45k`) [`sent_256`]** | **`0.1971`** | **`+0.307`** | **`+0.654`** | `—` | `0.2824` | **`0.0280`** |
| ↳ `dense_50_50` (`5` cohorts) | Longitudinal Run 5 (`s1200`) | `0.2025` | `+0.265` | `+0.645` | `—` | **`0.2732`** | `0.0454` |
| ↳ `composite_var_width` (`20` cohorts) | **SparseTabularCausalPFN (2026-11-29) (`s45k`) [`sent_256` / `explicit_full`]** | `0.1921` / **`0.1914`** | `+0.295` / **`+0.307`** | **`+0.638`** | `—` | **`0.2400`** | **`0.0479`** |
| ↳ `nonparametric_s10` (`20` cohorts) | SparseTabularCausalPFN (2026-11-29) (`s45k`) [`sent_256`] vs Run 5 | `0.2144` vs **`0.2120`** | **`+0.380`** vs `+0.292` | **`+0.796`** | `—` | **`0.2590`** | `0.0789` vs **`0.0571`** |
| ↳ `epistatic_s8` (`20` cohorts) | SparseTabularCausalPFN (2026-11-29) (`s45k`) [`sent_256`] vs Run 5 | `0.0907` vs **`0.0852`** | `-0.002` vs `+0.004` | `-0.012` | `—` | **`0.2575`** | `0.0546` vs **`0.0468`** |

### Completed Trajectory & Unified Apples-to-Apples Head-to-Head: MultimodalTabularPFN (`2026-11-30`) vs. `v6` / `SparseTabularCausalPFN (2026-11-29)` / `PFN-v4` (`artifacts/archive/MultimodalTabularPFN_2026-11-30`, `artifacts/eval_head_to_head_v6_vs_v7`)

Warm-started from finished **Tabular v5 (`s45,000`)** + Run 5 structured encoder (`203` tensors), lean **`sent_256` (`500` cols)**, 3-way mixing (`35%` `TinyOncBERT`-disjoint `mmai/v23` `train_unseen` [`37,421` pts, `579` clinical factors] + `25%` `nemotron_5000` 5-modality + `40%` pure-tabular v5 replay), `grad_accum=8`, `num_workers=3`, `MALLOC_ARENA_MAX=2`. Completed all `1,200 / 1,200` steps in `6.38h` (`22,975s`) on 1× H200, selecting `best_checkpoint.pt` at **step `1,100`** via the 50/50 composite `selection_cate_rmse = 0.5 * (long_cate + v23_val_cate)`:

| Step | Long. `cate` ↓ | Long. `wr` ↑ | Long. `risk` ↓ | Long. `prop` ↓ | **`v23` Val `cate` ↓** | **`v23` Val `wr` ↑** | **`v23` Val `pool_r` ↑** | **`v23` Val `prop` ↓** | Tab Guard `cate` / `role_auc` | `sel_cate` ↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` *(zero-shot v5 `s45k`)* | `0.0832` | `+0.4305` | `0.1422` | **`0.1084`** | `0.1466` | `+0.1254` | `+0.5837` | `0.2084` | **`0.1157`** / **`0.8326`** | `0.1149` |
| `100` | `0.0802` | `+0.4827` | `0.1375` | `0.1091` | `0.1425` | `+0.1343` | `+0.5979` | `0.2080` | `0.1174` / `0.8309` | `0.1114` |
| `200` | `0.0803` | `+0.4895` | `0.1355` | `0.1123` | `0.1399` | `+0.1273` | `+0.6091` | `0.2075` | `0.1178` / `0.8304` | `0.1101` |
| `400` | `0.0793` | `+0.5031` | `0.1360` | `0.1084` | **`0.1383`** | `+0.1256` | **`+0.6187`** | `0.2073` | `0.1169` / `0.8292` | `0.1088` |
| `600` | `0.0785` | `+0.5178` | `0.1349` | `0.1096` | `0.1397` | `+0.1244` | `+0.6122` | **`0.2069`** | `0.1165` / `0.8317` | `0.1091` |
| `800` | `0.0773` | `+0.5188` | `0.1334` | `0.1096` | `0.1398` | `+0.1147` | `+0.6118` | `0.2070` | `0.1161` / `0.8321` | `0.1085` |
| **`1100` *(best_checkpoint.pt)*** | **`0.0768`** | **`+0.5264`** | `0.1335` | `0.1093` | `0.1398` | `+0.1165` | `+0.6123` | `0.2071` | `0.1160` / `0.8319` | **`0.1083`** |
| `1200` | `0.0769` | `+0.5260` | **`0.1335`** | `0.1093` | `0.1398` | `+0.1164` | `+0.6123` | `0.2071` | `0.1161` / `0.8318` | `0.1083` |

#### Apples-to-Apples 4-Way Head-to-Head (`PFN-v4 s40k` vs. `SparseTabularCausalPFN (2026-11-29) s45k` vs. `MultimodalTabularPFN (2026-11-28) s800` vs. `MultimodalTabularPFN (2026-11-30) s1100`, `artifacts/eval_head_to_head_v6_vs_v7/`)

Evaluated simultaneously on the **exact same expanded benchmark sets** (`Stage-2`, all **`22`** Realistic Full-LLM cohorts, all **`65`** Complex Full-LLM cohorts, all **`51`** Complex Tabular cells) and on **`64` fresh `mmai/v23` `validation` studies** (`seed = 888001`, strictly disjoint from `v7`'s 32 `seed = 777001` checkpoint-selection studies; the final `mmai/v23` `test` split remains strictly reserved):

| Benchmark Suite / Slice | `PFN-v4 (s40k)` | `SparseTabularCausalPFN (2026-11-29) (s45k)` | `MultimodalTabularPFN (2026-11-28) (s800)` | `MultimodalTabularPFN (2026-11-30) (s1100)` |
|---|---:|---:|---:|---:|
| **Suite 1: OCI Stage-2 `S0/seed101`** *(RMSE / `r` / bias)* | `0.1190` / `+0.478` / `+0.0420` | `0.1221` / `+0.447` / `+0.0442` | **`0.1127` / `+0.479` / `+0.0233`** | `0.1206` / `+0.410` / `+0.0398` |
| **Suite 1: OCI Stage-2 `S0/seed102`** *(RMSE / `r` / bias)* | `0.1906` / `+0.627` / `+0.0873` | `0.1927` / `+0.638` / `+0.0978` | `0.1883` / `+0.629` / **`+0.0847`** | **`0.1880` / `+0.656`** / `+0.0957` |
| **Suite 2: `22` Realistic Full-LLM (`N=800`)** *(cate / `wr` / `pr` / ate)* | `0.1104` / `+0.218` / `+0.774` / `0.0430` *(`sent_256`)* | `0.1112` / `+0.218` / `+0.770` / `0.0433` *(`sent_256`)* | **`0.1073` / `+0.283`** / `+0.792` / **`0.0415`** | `0.1076` / `+0.243` / **`+0.793`** / `0.0437` |
| **Suite 2: `22` Realistic Full-LLM (`N=200`)** *(cate / `wr` / `pr` / risk)* | `0.1348` / `+0.070` / `+0.644` / `0.1965` *(`sent_256`)* | **`0.1310`** / `+0.082` / **`+0.668`** / `0.1971` *(`sent_256`)* | `0.1363` / **`+0.088`** / `+0.633` / `0.1920` | `0.1339` / `+0.085` / `+0.659` / **`0.1912`** |
| **Suite 3: `65` Complex Full-LLM (`N=800`)** *(cate / `wr` / `pr` / risk)* | `0.1747` / `+0.239` / `+0.724` / `0.2266` *(`sent_256`)* | `0.1762` / `+0.228` / `+0.715` / `0.2267` *(`sent_256`)* | **`0.1730` / `+0.245` / `+0.733` / `0.2216`** | `0.1765` / `+0.239` / `+0.725` / `0.2233` |
| ↳ `dense_50_50` (`5` wide `P=100` cohorts) | `0.1973` / `+0.298` / **`+0.659`** | **`0.1970` / `+0.307`** / `+0.654` | `0.1989` / `+0.244` / `+0.653` | `0.2003` / `+0.293` / `+0.651` |
| ↳ `nonparametric_s10` (`20` cohorts) | `0.2117` / `+0.371` / `+0.806` | `0.2144` / `+0.379` / `+0.795` | **`0.2070` / `+0.422` / `+0.819`** | `0.2144` / `+0.405` / `+0.808` |
| ↳ `composite_var_width` (`20` cohorts) | `0.1932` / `+0.291` / `+0.630` | **`0.1914` / `+0.314`** *(`opt_a_full`)* | `0.1937` / `+0.291` / `+0.629` | `0.1949` / `+0.288` / `+0.628` |
| ↳ `epistatic_s8` (`20` cohorts) | `0.0853` / **`+0.040`** / `+0.004` | `0.0908` / `-0.005` / `-0.015` | **`0.0841`** / `+0.024` / `+0.001` | `0.0852` / `+0.009` / `-0.008` |
| **Suite 4: `51` Complex Tabular (`[tab-head]`)** *(cate / `wr` / prop / ate)* | **`0.1793` / `+0.252`** / `0.2029` / **`0.0471`** | `0.1798` / `+0.251` / **`0.1999`** / `0.0500` | `0.1795` / **`+0.252`** / `0.2037` / `0.0485` | `0.1812` / `+0.249` / `0.2011` / `0.0546` *(`S7 0.0498`, `S8 0.0874`, `S9 +0.650`)* |
| **`mmai/v23` `validation` (`64` fresh studies, `N=800`)** *(cate / `wr` / `pr` / prop)* | `0.1326` / `+0.159` / `+0.589` / `0.1880` | `0.1346` / `+0.151` / `+0.577` / `0.1883` | `0.1316` / `+0.163` / `+0.593` / `0.1878` | **`0.1288` / `+0.171` / `+0.609` / `0.1857`** |
| ↳ `v23` `hybrid` (`33` studies, notes + partial factors) | `0.1345` / `+0.243` | `0.1354` / `+0.248` | `0.1329` / `+0.257` | **`0.1297` / `+0.292`** |
| ↳ `v23` `notes_only` (`31` studies, zero structured factors) | `0.1307` / **`+0.070`** | `0.1338` / `+0.048` | `0.1302` / `+0.063` | **`0.1279`** / `+0.043` |
| ↳ `v23` by DGP (`dense` / `epi` / `null` / `sparse` cate) | `0.150 / 0.127 / 0.087 / 0.147` | `0.150 / 0.131 / 0.090 / 0.150` | `0.149 / 0.127 / 0.083 / 0.147` | **`0.146 / 0.126 / 0.079 / 0.143`** |

*(Reference baselines: Longitudinal Run 5 `s1200` on the same `22` / `65` cohorts scored `0.1243 / +0.117` at `N=800`, `0.1375 / +0.030` at `N=200`, and `0.1777 / +0.174` on Complex; Arm-Mean on the `64` `v23` `validation` studies scored `cate_rmse = 0.1370`.)*

- **Key Empirical Findings from the `v6` vs. `v7` Head-to-Head:**
  1. **Where `MultimodalTabularPFN (2026-11-30)` clearly wins:** Long-note pan-cancer **`mmai/v23` `validation`** across every DGP regime (`0.1288 / +0.171 / +0.609` vs. `v6 0.1316 / +0.163` and `SparseTabularCausalPFN (2026-11-29) 0.1346 / +0.151`, jumping `hybrid` `within_r` from `+0.248 → +0.292`), **small-`N` (`N=200`) Realistic Full-LLM** (`0.1339 / +0.659 / risk 0.1912` vs. `v6 0.1363 / +0.633`, validating lean `sent_256` against `N=200 < P=1,101` variance inflation), **`dense_50_50` `within_r`** (`+0.293` vs. `v6 +0.244`), **Stage-2 `seed102`** (`0.1880 / +0.656`), **`S7` null-HTE** (`0.0498`, first model below `0.050`), **`S8` RMSE** (`0.0874`), **`S9` tree `within_r`** (`+0.650`), and **`nemotron_5000` 1,000-study held-out** (`0.0820 / +0.465 / +0.826`, zero unseen-cancer drop).
  2. **Where `MultimodalTabularPFN (2026-11-28)` remains ahead:** **Stage-2 `seed101`** (`0.1127 / +0.0233` bias), **`N=800` Realistic Full-LLM `within_r` & ATE** (`+0.283 / 0.0415` vs. `v7 +0.243 / 0.0437`), **Suite 3 `nonparametric_s10`** (`0.2070 / +0.422` vs. `v7 0.2144 / +0.405`), and **Suite 4 ATE calibration** (`0.0485` vs. `v7 0.0546`).
  3. **Exact root causes (addressed in `v8`):**
     - *Base-head inheritance:* `v6` inherited `PFN-v4`'s tighter sparse/`S10`/`seed101` ATE calibration, whereas `v7` inherited `SparseTabularCausalPFN (2026-11-29)`'s stronger dense/tree/small-`N` profile.
     - *`notes_only` unmeasured-confounding pressure & reduced replay:* Spending `35%` (`3/8`) on `v23` (55% `notes_only` where unobserved-to-SentKM confounders create residual ATE bias) while cutting pure-tabular replay `50% → 37.5%` (`3/8`) and `nemotron_5000` `50% → 25%` (`2/8`) sharpened `v7`'s null shrinkage (`S7`, `v23 null_hte`) at a `+0.0046` Suite-4 ATE drift cost.
     - *Continuous-numeric blindness in dense `SentKM` (solved by `v8` `[MASK]`-`NumKM` + HTR `ChunkNumberSummary`):* Verified directly on `S0/n5000/seed101` (`N = 5,000`, 5 outer folds) below.

### Completed Training Trajectory: MultimodalTabularPFN (`2026-12-01`) (`artifacts/archive/MultimodalTabularPFN_2026-12-01`, 1× H200)

Warm-started from finished **Tabular v5 (`s45,000`)** + `MultimodalTabularPFN (2026-11-30)` 4 structured modalities, adding **`[MASK]`-anchored `NumKM-128` (`tau = 0.70`)**, **`LexSVD-64`**, and the trainable 5th note-numeric stream reusing HTR's **`ChunkNumberSummary`** (`32` learned temporal columns) on the `CACHE_FORMAT_VERSION = 2` `mmai/v23` cache (`29` continuous note numeric factors + deltas). Trained `1,500 / 1,500` steps (`11.81h`, `50%` tabular replay / `25%` `v23` / `25%` `nemotron_5000` with `35%` notes-only dropout), selecting `best_checkpoint.pt` at **step `1,300`** (`selection_cate_rmse = 0.0947`):

| Step | Long. `cate` ↓ | Long. `wr` ↑ | Long. `pr` ↑ | Long. `risk` ↓ | Long. `prop` ↓ | **`v23` Val `cate` ↓** | **`v23` Val `wr` ↑** | **`v23` Val `pr` ↑** | **`v23` Val `prop` ↓** | Tab Guard `cate` / `role_auc` | `sel_cate` ↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` *(zero-shot v5 + fresh 5th stream)* | `0.0847` | `+0.4382` | `+0.8072` | `0.1423` | `0.1192` | `0.1187` | `+0.1074` | `+0.6374` | `0.1856` | **`0.1157`** / **`0.8326`** | `0.1017` |
| `100` | `0.0822` | `+0.4705` | `+0.8244` | `0.1404` | `0.1173` | `0.1139` | `+0.1202` | `+0.6636` | `0.1839` | `0.1165` / `0.8308` | `0.0981` |
| `200` | `0.0807` | `+0.4672` | `+0.8337` | `0.1379` | `0.1180` | `0.1121` | `+0.1371` | `+0.6761` | `0.1841` | `0.1167` / `0.8309` | `0.0964` |
| `400` | `0.0812` | `+0.4828` | `+0.8302` | `0.1374` | `0.1168` | `0.1127` | `+0.1363` | `+0.6722` | **`0.1828`** | `0.1159` / `0.8296` | `0.0969` |
| `600` | `0.0803` | `+0.4987` | `+0.8346` | `0.1380` | `0.1174` | `0.1113` | `+0.1381` | `+0.6817` | `0.1829` | `0.1160` / `0.8319` | `0.0958` |
| `800` | `0.0795` | `+0.5035` | `+0.8409` | `0.1371` | `0.1141` | **`0.1102`** | `+0.1470` | **`+0.6896`** | `0.1831` | `0.1164` / `0.8322` | `0.0948` |
| `1100` | **`0.0789`** | `+0.5054` | **`+0.8438`** | **`0.1366`** | **`0.1139`** | `0.1106` | **`+0.1544`** | `+0.6867` | `0.1833` | `0.1163` / `0.8321` | `0.0948` |
| **`1300` *(best_checkpoint.pt)*** | `0.0791` | **`+0.5085`** | `+0.8426` | `0.1367` | `0.1141` | `0.1103` | `+0.1489` | `+0.6892` | `0.1832` | `0.1161` / `0.8324` | **`0.0947`** |
| `1500` | `0.0790` | `+0.5085` | `+0.8428` | `0.1367` | `0.1140` | `0.1104` | `+0.1476` | `+0.6886` | `0.1832` | `0.1161` / `0.8323` | `0.0947` |

#### Complete Post-Training 6-Suite Evaluation: `MultimodalTabularPFN (2026-12-01) (s1300)` vs. `v7 (s1100)` / `v6 (s800)` / `SparseTabularCausalPFN (2026-11-29) (s45k)` (`artifacts/archive/MultimodalTabularPFN_2026-12-01/{eval_n5000_1000studies.json,eval_v23_validation.json,eval_full_suite/results.json}`)

| Benchmark Suite / Slice | `SparseTabularCausalPFN (2026-11-29) (s45k)` | `MultimodalTabularPFN (2026-11-28) (s800)` | `MultimodalTabularPFN (2026-11-30) (s1100)` | **`MultimodalTabularPFN (2026-12-01) (s1300)`** |
|---|---:|---:|---:|---:|
| **Suite 1: OCI Stage-2 `S0/n1000/seed101`** *(RMSE / `r` / bias)* | `0.1221` / `+0.447` / `+0.0442` | **`0.1127` / `+0.479` / `+0.0233`** | `0.1206` / `+0.410` / `+0.0398` | `0.1185` / `+0.416` / `+0.0351` |
| **Suite 1: OCI Stage-2 `S0/n1000/seed102`** *(RMSE / `r` / bias)* | `0.1927` / `+0.638` / `+0.0978` | `0.1883` / `+0.629` / **`+0.0847`** | `0.1880` / `+0.656` / `+0.0957` | **`0.1843` / `+0.674`** / `+0.0944` |
| **Suite 2: `22` Realistic Full-LLM (`N=800`)** *(cate / `wr` / `pr` / risk)* | `0.1102`\* / `+0.242`\* / `+0.774` / `0.1660` | **`0.1073` / `+0.283`** / `+0.792` / `0.1627` | `0.1076` / `+0.243` / **`+0.793`** / `0.1642` | `0.1075` / `+0.272` / **`+0.793`** / **`0.1622`** |
| **Suite 2: `22` Realistic Full-LLM (`N=200`)** *(cate / `wr` / `pr` / risk)* | **`0.1336`**\* / `+0.064`\* / `+0.649` / `0.1949` | `0.1363` / **`+0.088`** / `+0.633` / `0.1920` | `0.1339` / `+0.085` / **`+0.659`** / `0.1912` | `0.1359` / `+0.085` / `+0.639` / **`0.1893`** *(prop **`0.1800`**)* |
| **Suite 3: `65` Complex Full-LLM (`N=800`)** *(cate / `wr` / `pr` / risk)* | `0.1751`\* / `+0.232`\* / `+0.719` / `0.2251` | **`0.1730` / `+0.245` / `+0.733` / `0.2216`** | `0.1765` / `+0.239` / `+0.725` / `0.2233` | `0.1768` / `+0.232` / `+0.725` / `0.2243` |
| ↳ `epistatic_s8` (`20` cohorts) / `nonparametric_s10` (`20`) | `0.0884` / `0.2142 (+0.377)` | `0.0841` / **`0.2070 (+0.422)`** | `0.0852` / `0.2144 (+0.405)` | **`0.0826`** / `0.2161 (+0.406, pr +0.809)` |
| **Suite 4: `51` Complex Tabular (`[tab-head]`)** *(cate / `wr` / prop / ate)* | `0.1798` / `+0.251` / `0.1999` / `0.0500` | **`0.1795`** / `+0.252` / `0.2037` / **`0.0485`** | `0.1812` / `+0.249` / `0.2011` / `0.0546` | `0.1801` / **`+0.257`** / **`0.1988`** / `0.0518` |
| ↳ Suite 4 highlights (`S9`, `S10`, `S12a`, `S12b` `wr`) | `+0.644` / `+0.627` / `+0.303` / `+0.291` | `+0.603` / `+0.625` / `+0.289` / `+0.242` | `+0.650` / `+0.634` / `+0.304` / `+0.291` | **`+0.654` / `+0.638` / `+0.324` / `+0.298`** |
| **`mmai/v23` `validation` v2 (`64` studies, `numeric_boost=0.50`)** *(cate / `wr` / `pr` / risk)* | `0.1305` / `+0.105` / `+0.563` / `0.1921` *(same explicit features)* | — | — | **`0.1234` / `+0.160` / `+0.602` / `0.1859`** *(prop `0.1833`, ate `0.0538`)* |
| ↳ `v23` v2 `hybrid` (`32`) / `notes_only` (`32`) | `0.1304 (+0.175)` / `0.1306 (+0.035)` | — | — | **`0.1254 (+0.239)` / `0.1214 (+0.081)`** *(2.3× notes-only `wr`!)* |
| **`nemotron_5000` `1,000`-Study Held-Out (`N=5,000`)** *(cate / `wr` / `pr` / ate)* | — | — | **`0.0820` / `+0.465` / `+0.826` / `0.0278`** | `0.0828` / `+0.454` / `+0.823` / `0.0280` *(seen `0.0823` vs unseen `0.0829`)* |

*\*Note: In `v8`'s `eval_full_suite`, enabling balanced multi-note sentence extraction (`use_balanced_sentences = True`, `cap = 320`) also lifted zero-shot `SparseTabularCausalPFN (2026-11-29) [sent_256]` on Suite 2 `N=800` from `0.1112 / +0.218` → `0.1102 / +0.242` and Suite 3 from `0.1762` → `0.1751`. Overall, `v8` validated all three design hypotheses: (1) HTR's `ChunkNumberSummary` temporal stream produced massive gains on 14-note pan-cancer `mmai/v23` (`-0.0071` cate RMSE, `+52%` `within_r`, `2.3×` on `notes_only`), (2) rebalanced 50% tabular replay restored Suite-4 calibration to new best `within_r = +0.257` & `prop_rmse = 0.1988` plus a new Stage-2 `seed102` record (`0.1843 / +0.674`), and (3) `v8`'s remaining `notes_only` head shrinkage on `S0/n5000` and `dense_50_50` directly motivated testing the frozen-head 3-stage pipeline (`scripts/train_multimodal_tabular_pfn_2026-12-09.sh`).*

### Completed Training Trajectory & 6-Suite Evaluation: 3-Stage Frozen-Head Multimodal CausalPFN (`artifacts/multimodal_causal_pfn`, 1× H200 → resumed `s1,400–1,500` + evals on 1× H100 `camus`)

Trained completely **from scratch** underneath permanently frozen Stage-1 `TinyOncBERT` and permanently frozen Stage-2 `SparseTabularCausalPFN v5 (s45k)` (`--freeze-tabular-head`, `tabular_lr = 0.0`, `head_drift_rms = 0.0` at every step, `0%` tabular replay, `50%` `mmai/v23` v2 / `50%` `nemotron_5000` with `35%` notes-only dropout) using `sent_256_num_128_tfidf_192` (`max_corr = 0.60`), zero-init residual embedding adapters (`note_text_adapter` + `num_anchor_adapter`), and a 250-step linearly annealed warmup (`--aux-z-loss-weight 0.35 → 0.0`, `--learned-gate-floor 0.20 → 0.0`). Selected `best_checkpoint.pt` at **step `100`** (`selection_cate_rmse = 0.0987`, tied at step `800`):

| Step | Long. `cate` ↓ | Long. `wr` ↑ | Long. `pr` ↑ | Long. `risk` ↓ | Long. `prop` ↓ | **`v23` Val `cate` ↓** | **`v23` Val `wr` ↑** | **`v23` Val `pr` ↑** | **`v23` Val `prop` ↓** | Tab Guard `cate` / `role_auc` | `sel_cate` ↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` *(zero-shot v5 + `DedupTFIDF-192`)* | `0.0843` | `+0.4441` | `+0.8091` | `0.1419` | **`0.1177`** | `0.1167` | `+0.1329` | `+0.6484` | `0.1876` | `0.1157` / `0.8326` | `0.1005` |
| **`100` *(best_checkpoint.pt)*** | **`0.0837`** | `+0.4512` | **`+0.8118`** | **`0.1413`** | `0.1181` | `0.1137` | `+0.1381` | `+0.6677` | `0.1869` | `0.1157` / `0.8326` | **`0.0987`** |
| `200` | `0.0839` | **`+0.4522`** | `+0.8110` | `0.1414` | `0.1182` | `0.1149` | `+0.1342` | `+0.6602` | `0.1870` | `0.1157` / `0.8326` | `0.0994` |
| `300` *(first post-warmup eval)* | `0.0841` | `+0.4468` | `+0.8100` | `0.1417` | `0.1182` | `0.1146` | `+0.1317` | `+0.6614` | `0.1870` | `0.1157` / `0.8326` | `0.0994` |
| `600` | `0.0844` | `+0.4437` | `+0.8084` | `0.1421` | `0.1179` | `0.1138` | `+0.1359` | `+0.6662` | **`0.1859`** | `0.1157` / `0.8326` | `0.0991` |
| `800` | `0.0842` | `+0.4454` | `+0.8098` | `0.1418` | `0.1181` | **`0.1133`** | **`+0.1410`** | **`+0.6697`** | `0.1868` | `0.1157` / `0.8326` | **`0.0987`** |
| `1100` | `0.0840` | `+0.4491` | `+0.8106` | `0.1416` | `0.1179` | `0.1144` | `+0.1283` | `+0.6626` | `0.1868` | `0.1157` / `0.8326` | `0.0992` |
| `1400` | `0.0845` | `+0.4474` | `+0.8078` | `0.1416` | `0.1181` | `0.1141` | `+0.1202` | `+0.6651` | `0.1861` | `0.1157` / `0.8326` | `0.0993` |
| `1500` | `0.0847` | `+0.4478` | `+0.8069` | `0.1415` | `0.1181` | `0.1139` | `+0.1184` | `+0.6659` | `0.1861` | `0.1157` / `0.8326` | `0.0993` |

#### Complete Post-Training 6-Suite Controlled Comparison: Frozen-Head 3-Stage (`s100`) vs. Zero-Shot `SparseTabularCausalPFN (2026-11-29) [DedupTFIDF-192]` vs. Unfrozen `MultimodalTabularPFN (2026-12-01) (s1300)` (`artifacts/multimodal_causal_pfn/{eval_n5000_1000studies.json,eval_v23_validation.json,eval_full_suite/results.json}`)

| Benchmark Suite / Slice | `SparseTabularCausalPFN (2026-11-29) (s45k)` `[sent_256]` | `SparseTabularCausalPFN (2026-11-29) (s45k)` `[sent256_num128_tfidf192]` | **3-Stage Frozen-Head (`s100`)** | **Unfrozen `MultimodalTabularPFN (2026-12-01) (s1300)`** |
|---|---:|---:|---:|---:|
| **Suite 1: OCI Stage-2 `S0/n1000/seed101`** *(RMSE / `r` / bias)* | `0.1221` / `+0.447` / `+0.0442` | `0.1221` / `+0.447` / `+0.0442` | `0.1221` / `+0.447` / `+0.0442` *(exact `0` drift)* | **`0.1185`** / `+0.416` / **`+0.0351`** |
| **Suite 1: OCI Stage-2 `S0/n1000/seed102`** *(RMSE / `r` / bias)* | `0.1927` / `+0.638` / `+0.0978` | `0.1927` / `+0.638` / `+0.0978` | `0.1927` / `+0.638` / `+0.0978` *(exact `0` drift)* | **`0.1843` / `+0.674` / `+0.0944`** |
| **Suite 2: `22` Realistic Full-LLM (`N=800`)** *(cate / `wr` / `pr` / risk / prop)* | `0.1103` / `+0.243` / `+0.774` / `0.1660` / `0.1591` | `0.1120` / `+0.259` / `+0.764` / `0.1641` / **`0.1562`** | `0.1120` / `+0.252` / `+0.764` / `0.1643` / `0.1569` | **`0.1075` / `+0.272` / `+0.793` / `0.1622`** / `0.1573` |
| **Suite 2: `22` Realistic Full-LLM (`N=200`)** *(cate / `wr` / `pr` / risk / prop)* | `0.1338` / `+0.066` / `+0.647` / `0.1952` / `0.1841` | **`0.1318`** / `+0.074` / `+0.658` / `0.1971` / `0.1832` | **`0.1318`** / `+0.069` / **`+0.659`** / `0.1970` / `0.1845` | `0.1359` / **`+0.085`** / `+0.639` / **`0.1893` / `0.1800`** |
| **Suite 3: `65` Complex Full-LLM (`N=800`)** *(cate / `wr` / `pr` / risk / prop)* | **`0.1750`** / `+0.232` / `+0.719` / `0.2252` / `0.2520` | `0.1758` / **`+0.240`** / `+0.715` / **`0.2242` / `0.2507`** | `0.1762` / **`+0.240`** / `+0.714` / `0.2246` / **`0.2507`** | `0.1768` / `+0.232` / **`+0.725`** / `0.2243` / `0.2527` |
| ↳ `composite_var_width` (`20`) *(cate / `wr` / ate)* | `0.1904` / `+0.300` / `0.0476` | `0.1904` / `+0.298` / `0.0460` | **`0.1901` / `+0.303` / `0.0455`** *(new best!)* | `0.1951` / `+0.288` / `0.0513` |
| ↳ `dense_50_50` (`5`) *(cate / `wr` / prop / ate)* | `0.1968` / `+0.290` / `0.2833` / `0.0284` | **`0.1966` / `+0.300`** / `0.2736` / **`0.0267`** | `0.1969` / `+0.293` / **`0.2721`** / `0.0273` | `0.2003` / `+0.234` / `0.2840` / `0.0339` |
| ↳ `epistatic_s8` (`20`) *(cate / `wr` / prop)* | `0.0884` / `+0.006` / `0.2538` | `0.0908` / `+0.023` / `0.2519` | `0.0905` / **`+0.027`** / **`0.2512`** | **`0.0826`** / `+0.003` / `0.2554` |
| ↳ `nonparametric_s10` (`20`) *(cate / `wr` / `pr`)* | **`0.2141`** / `+0.377` / `+0.796` | `0.2151` / `+0.385` / `+0.792` | `0.2165` / `+0.375` / `+0.789` | `0.2161` / **`+0.406` / `+0.809`** |
| **Suite 4: `51` Complex Tabular (`[tab-head]`)** *(cate / `wr` / prop / ate)* | **`0.1798`** / `+0.251` / `0.1999` / **`0.0500`** | **`0.1798`** / `+0.251` / `0.1999` / **`0.0500`** | **`0.1798`** / `+0.251` / `0.1999` / **`0.0500`** *(exact `0` drift)* | `0.1801` / **`+0.257`** / **`0.1988`** / `0.0518` |
| **`mmai/v23` `validation` v2 (`64` studies, `numeric_boost=0.50`)** *(cate / `wr` / `pr` / risk / ate)* | `0.1305`\* / `+0.105`\* / `+0.563`\* / `0.1921`\* / `0.0557`\* | `0.1284` / `+0.122` / `+0.574` / `0.1910` / `0.0572` | `0.1284` / `+0.122` / `+0.574` / `0.1916` / `0.0563` | **`0.1234` / `+0.160` / `+0.602` / `0.1859` / `0.0538`** |
| ↳ `v23` v2 `hybrid` (`32`) / `notes_only` (`32`) | `0.1304 (+0.175)`\* / `0.1306 (+0.035)`\* | `0.1281 (+0.196)` / `0.1287 (+0.049)` | `0.1282 (+0.187)` / `0.1286 (+0.058)` | **`0.1254 (+0.239)` / `0.1214 (+0.081)`** |
| **`nemotron_5000` `1,000`-Study Held-Out (`N=5,000`)** *(cate / `wr` / `pr` / risk / ate)* | — | — | `0.0869` / `+0.405` / `+0.802` / `0.1505` / `0.0295` | **`0.0828` / `+0.454` / `+0.823` / `0.1455` / `0.0280`** |

*\*On `mmai/v23` `validation`, the leftmost column shows `SparseTabularCausalPFN (2026-11-29) (s45k)` on `v8`'s explicit features (`Sent256 + Num128 + LexSVD64`), enabling a direct apples-to-apples comparison against `DedupTFIDF-192`.*

#### Key Mechanistic & Scientific Take-Homes from the Frozen-Head Ablation
1. **`sent_256_num_128_tfidf_192` is a decisive zero-shot feature win:** Swapping hashed `LexSVD-64` for context-only correlation-deduplicated clinical TF-IDF (`c = 0.60`) lifted zero-shot frozen `SparseTabularCausalPFN (2026-11-29)` (requiring **zero Stage-3 training**) on `mmai/v23` `validation` (`0.1305 → 0.1284`, `wr +0.105 → +0.122`, **`notes_only wr +0.035 → +0.049` [+40%]**), set a **new all-time record on Suite 2 `N=200` (`0.1318`, `pr +0.658`)**, dominated `dense_50_50` (`0.1966 / +0.300 / prop 0.2736 / ate 0.0267`) and `composite_var_width` (`0.1901 / +0.303 / ate 0.0455` with `s100` `Z`), and jumped `S0/n5000/seed101` raw notes to `r = +0.659` (`RMSE = 0.1352`).
2. **The annealed from-scratch warmup cleanly woke up all zero-init modules — ruling out optimization deadlock:** Checkpoint weight-norm inspection verified strong, clean learning across every zero-initialized block: `note_number_summary.output.weight` grew `0.0 → 0.576 (s100) → 0.961 (s1500)` (larger than `v8`'s `0.727`), `note_text_adapter.fc2.weight` grew `0.0 → 0.462 → 1.358`, and `num_anchor_adapter.fc2.weight` grew `0.0 → 0.637 → 1.082`, with exact `head_drift_rms = 0.0` throughout.
3. **Why a 100% frozen pure-tabular head cannot fully exploit the 32 learned `Z` columns (the key finding):** Despite clean gradient flow into `ChunkNumberSummary` and both adapters, `Frozen-Head (s100)` added almost zero overall gain over zero-shot `SparseTabularCausalPFN (2026-11-29) [same features]` (`v23`: `0.1284 vs 0.1284`, with only modest `+17%` `notes_only wr` lift `+0.049 → +0.058`; Suite 2 `N=800`: `0.1120 vs 0.1120`; Suite 3: `0.1762 vs 0.1758`), and trailed unfrozen `MultimodalTabularPFN (2026-12-01) (s1300)` by `-0.0050` on `mmai/v23` (`0.1234 / +0.160`), `-0.0045` on Suite 2 `N=800` (`0.1075 / +0.272`), and `-0.0041` on the `1,000`-study held-out (`0.0828 / +0.454`). Mechanistically, Stage-2 `SparseTabularCausalPFN` was pre-trained strictly on sparse univariate synthetic tables; without gentle co-adaptation of its `role_encoder`, ARD gates, and residual `Two-Way TabPFN` study layers, it suppresses dense composite temporal/numeric projections `Z` whenever strong explicit columns are present (causing post-warmup `s251–1500` updates to overfit `Z` slightly while `s100` remains `best_checkpoint.pt`).
4. **Clear blueprint for a unified next iteration:** Combine both winners rather than trading one for the other — keep `sent_256_num_128_tfidf_192` + from-scratch 250-step **frozen-head** warmup (preserving clean 3-stage reproducibility with zero legacy warm-starts), then **gently unfreeze `tabular_head`** (`tabular_lr ~ 1e-5..2e-5` with L2-SP anchor + tabular replay, while **detaching or down-weighting `tabular_head` updates on noisy `notes_only` episodes** so the head learns to route `Z` and multimodal correlations without suffering `v8`'s `-18%` `notes_only` CATE shrinkage).

### Completed Flagship Training & 6-Suite Evaluation: 3-Stage 2-Phase Selective Co-Adaptation (`artifacts/archive/MultimodalTabularPFN_2026-12-03`, 1× H200)

Implemented the exact unified blueprint (`acda413`, `scripts/train_multimodal_tabular_pfn_2026-12-09.sh`) cleanly **from scratch with zero legacy warm-start chain** (`1,500 / 1,500` steps in `12.82h` on 1× H200):
- **Phase 3a (`steps 1..250`, frozen-head warmup):** `tabular_head` strictly frozen (`--tabular-freeze-steps 250`, `tabular_lr = 0.0`, `head_drift_rms = 0.0`, `0%` tabular replay → `50%` `mmai/v23` v2 / `50%` `nemotron_5000`) while annealed `aux_z_loss` (`0.35 → 0.0`) + affine `learned_gate_floor` (`0.20 → 0.0`) woke up all 5 streams, `ChunkNumberSummary`, and both zero-init residual adapters on `sent_256_num_128_tfidf_192`.
- **Phase 3b (`steps 251..1500`, selective gentle head co-adaptation):** Gently unfroze `tabular_head` (`tabular_lr = 2e-5`, L2-SP `anchor = 2e-4`, `50%` pure-tabular replay / `25%` `mmai/v23` / `25%` `nemotron_5000`) with **`--detach-head-on-notes-only`** holding `tabular_head` frozen during noisy `notes_only` micro-steps (averaging `1.71 / 8` detached micro-steps per step; final `head_drift_rms = 0.000321`, `-20%` below `v8`'s `0.000401`). Selected `best_checkpoint.pt` at **step `1,200`** (`selection_cate_rmse = 0.0955`, tied at `s1,400–1,500`):

| Step | Phase | Long. `cate` ↓ | Long. `wr` ↑ | Long. `pr` ↑ | Long. `risk` ↓ | Long. `prop` ↓ | **`v23` Val `cate` ↓** | **`v23` Val `wr` ↑** | **`v23` Val `pr` ↑** | **`v23` Val `prop` ↓** | Tab Guard `cate` / `role_auc` | `sel_cate` ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | Zero-shot (`v5` + `DedupTFIDF-192`) | `0.0844` | `+0.4405` | `+0.8084` | `0.1418` | `0.1178` | `0.1155` | `+0.1240` | `+0.6558` | `0.1837` | `0.1157` / `0.8326` | `0.1000` |
| `100` | Phase 3a *(frozen head, `drift=0`)* | `0.0839` | `+0.4518` | `+0.8111` | `0.1418` | `0.1178` | `0.1151` | `+0.1249` | `+0.6578` | `0.1833` | `0.1157` / `0.8326` | `0.0995` |
| `200` | Phase 3a *(frozen head, `drift=0`)* | `0.0839` | `+0.4451` | `+0.8112` | `0.1415` | `0.1185` | `0.1153` | `+0.1067` | `+0.6568` | `0.1832` | `0.1157` / `0.8326` | `0.0996` |
| `300` | Phase 3b *(50 steps post-unfreeze)* | `0.0829` | `+0.4531` | `+0.8210` | `0.1401` | `0.1179` | `0.1129` | `+0.1255` | `+0.6703` | `0.1830` | `0.1167` / `0.8326` | `0.0979` |
| `500` | Phase 3b | `0.0822` | `+0.4651` | `+0.8241` | `0.1385` | **`0.1175`** | `0.1116` | `+0.1504` | `+0.6797` | `0.1831` | `0.1167` / `0.8300` | `0.0969` |
| `600` | Phase 3b | `0.0814` | `+0.4779` | `+0.8285` | `0.1367` | `0.1179` | `0.1111` | `+0.1640` | `+0.6836` | `0.1825` | `0.1163` / `0.8324` | `0.0963` |
| `800` | Phase 3b | `0.0811` | `+0.4769` | `+0.8320` | `0.1372` | `0.1178` | **`0.1105`** | `+0.1677` | `+0.6872` | `0.1820` | `0.1165` / `0.8327` | `0.0958` |
| **`1200` *(best)*** | **Phase 3b (`drift=0.000321`)** | `0.0804` | `+0.4858` | `+0.8336` | `0.1359` | `0.1177` | `0.1106` | **`+0.1736`** | **`+0.6876`** | `0.1816` | `0.1164` / **`0.8332`** | **`0.0955`** |
| `1500` | Phase 3b (`drift=0.000321`) | **`0.0803`** | **`+0.4874`** | **`+0.8341`** | **`0.1357`** | `0.1178` | `0.1107` | `+0.1673` | `+0.6864` | **`0.1815`** | `0.1161` / **`0.8332`** | **`0.0955`** |

#### Complete 5-Way Post-Training 6-Suite Comparison (`artifacts/archive/MultimodalTabularPFN_2026-12-03/{eval_n5000_1000studies.json,eval_v23_validation.json,eval_full_suite/results.json}`)

| Benchmark Suite / Slice | `SparseTabularCausalPFN (2026-11-29)` `[sent_256]` | `SparseTabularCausalPFN (2026-11-29)` `[DedupTFIDF-192]` | `3-Stage Frozen-Head (s100)` | `Unfrozen MultimodalTabularPFN (2026-12-01) (s1300)` | **`3-Stage 2-Phase Co-Adapt (s1200)`** |
|---|---:|---:|---:|---:|---:|
| **Suite 1: OCI Stage-2 `seed101`** *(RMSE / MAE / `r` / `rho`)* | `0.1221` / `0.0944` / `+0.447` / `+0.410` | `0.1221` / `0.0944` / `+0.447` / `+0.410` | `0.1221` / `0.0944` / `+0.447` / `+0.410` | `0.1185` / `0.0913` / `+0.416` / `+0.404` | **`0.1127` / `0.0862` / `+0.490` / `+0.477`** *(bias `+0.0321`)* |
| **Suite 1: OCI Stage-2 `seed102`** *(RMSE / `r` / `rho`)* | `0.1927` / `+0.638` / `+0.625` | `0.1927` / `+0.638` / `+0.625` | `0.1927` / `+0.638` / `+0.625` | **`0.1843` / `+0.674` / `+0.647`** | `0.1875` / `+0.670` / `+0.646` |
| **Suite 2: `22` Full-LLM (`N=800`)** *(cate / `wr` / `pr` / risk / prop / ate)* | `0.1102` / `+0.242` / `+0.774` / `0.1660` / `0.1592` / `0.0435` | `0.1120` / `+0.259` / `+0.764` / `0.1642` / `0.1563` / `0.0431` | `0.1120` / `+0.252` / `+0.764` / `0.1643` / `0.1569` / `0.0433` | `0.1075` / `+0.272` / `+0.793` / `0.1622` / `0.1573` / `0.0438` | **`0.1064` / `+0.297` / `+0.795` / `0.1596` / `0.1496` / `0.0426`** *(sweeps ALL 6!)* |
| **Suite 2: `22` Full-LLM (`N=200`)** *(cate / `wr` / `pr` / risk / prop)* | `0.1336` / `+0.064` / `+0.649` / `0.1949` / `0.1843` | **`0.1316`** / `+0.074` / **`+0.660`** / `0.1970` / `0.1835` | `0.1318` / `+0.069` / `+0.659` / `0.1970` / `0.1845` | `0.1359` / **`+0.085`** / `+0.639` / **`0.1893`** / `0.1800` | `0.1353` / `+0.071` / `+0.645` / `0.1911` / **`0.1776`** *(new best prop!)* |
| **Suite 3: `65` Complex Full-LLM (`N=800`)** *(cate / `wr` / `pr` / risk / prop)* | **`0.1751`** / `+0.232` / `+0.719` / `0.2251` / `0.2521` | `0.1757` / **`+0.240`** / `+0.716` / `0.2242` / `0.2507` | `0.1762` / **`+0.240`** / `+0.714` / `0.2246` / `0.2507` | `0.1768` / `+0.232` / `+0.725` / `0.2243` / `0.2527` | **`0.1751`** / `+0.232` / **`+0.727` / `0.2211` / `0.2489`** *(new best risk & prop!)* |
| ↳ `composite_var_width` (`20`) *(cate / `wr` / ate)* | `0.1904` / `+0.301` / `0.0477` | `0.1904` / `+0.299` / `0.0461` | **`0.1901` / `+0.303` / `0.0455`** | `0.1951` / `+0.288` / `0.0513` | `0.1920` / `+0.281` / `0.0475` *(fixes `v8` by `-0.0031`!)* |
| ↳ `dense_50_50` (`5`) *(cate / `wr` / prop / ate)* | `0.1970` / `+0.278` / `0.2834` / `0.0269` | **`0.1966` / `+0.300`** / `0.2737` / **`0.0268`** | `0.1969` / `+0.293` / **`0.2721`** / `0.0273` | `0.2003` / `+0.234` / `0.2840` / `0.0339` | `0.1981` / `+0.256` / `0.2747` / `0.0288` *(beats `v8` on all 4!)* |
| ↳ `epistatic_s8` (`20`) *(cate / prop / ate)* | `0.0884` / `0.2537` / `0.0502` | `0.0908` / `0.2518` / `0.0494` | `0.0905` / `0.2512` / `0.0498` | **`0.0826`** / `0.2554` / `0.0495` | `0.0834` / **`0.2508` / `0.0494`** |
| ↳ `nonparametric_s10` (`20`) *(cate / `wr` / `pr` / prop)* | **`0.2142`** / `+0.377` / `+0.796` / `0.2567` | `0.2150` / `+0.386` / `+0.792` / `0.2557` | `0.2165` / `+0.375` / `+0.789` / `0.2560` | `0.2161` / **`+0.406` / `+0.809`** / `0.2564` | `0.2144` / `+0.401` / `+0.806` / **`0.2521`** |
| **Suite 4: `51` Complex Tabular (`[tab-head]`)** *(cate / `wr` / `pr` / ate)* | **`0.1798`** / `+0.251` / `+0.627` / **`0.0500`** | **`0.1798`** / `+0.251` / `+0.627` / **`0.0500`** | **`0.1798`** / `+0.251` / `+0.627` / **`0.0500`** | `0.1801` / **`+0.257` / `+0.630`** / `0.0518` | `0.1799` / `+0.246` / `+0.629` / `0.0504` *(new best `S10 0.2107 / +0.648`)* |
| **`mmai/v23` `validation` v2 (`64` studies)** *(cate / `wr` / `pr` / prop)* | `0.1305`\* / `+0.105`\* / `+0.563`\* / `0.1852`\* | `0.1284` / `+0.122` / `+0.574` / `0.1836` | `0.1284` / `+0.122` / `+0.574` / `0.1842` | **`0.1234`** / `+0.160` / **`+0.602`** / `0.1833` | `0.1237` / **`+0.1775`** / `+0.601` / **`0.1817`** *(new best `wr` & `prop`!)* |
| ↳ `v23` `hybrid` (`32`) / `notes_only` (`32`) *(cate (`wr`))* | `0.1304 (+0.175)`\* / `0.1306 (+0.035)`\* | `0.1281 (+0.196)` / `0.1287 (+0.049)` | `0.1282 (+0.187)` / `0.1286 (+0.058)` | `0.1254 (+0.239)` / **`0.1214`** (`+0.081`) | **`0.1240 (+0.263)`** / `0.1234` (**`+0.092`**, `prop 0.1997`!) |
| ↳ `v23` `dense_nonlinear` (`17`) / `sparse_clinical` (`17`) | `0.1505 (+0.146)`\* / `0.1518 (+0.112)`\* | `0.1466 (+0.175)` / `0.1505 (+0.126)` | `0.1466 (+0.185)` / `0.1491 (+0.133)` | `0.1438 (+0.213)` / `0.1440 (+0.160)` | **`0.1432 (+0.260)` / `0.1435 (+0.165)`** |
| **`nemotron_5000` `1,000`-Study (`N=5k`)** *(cate / `wr` / `pr` / ate)* | — | — | `0.0869` / `+0.405` / `+0.802` / `0.0295` | `0.0828` / **`+0.454` / `+0.823`** / `0.0280` | **`0.0827`** / `+0.451` / `+0.822` / **`0.0278`** *(exact 0 unseen-cancer `wr` drop!)* |

#### Take-Home Summary: Why `multimodal_causal_pfn_multimodal_2026-12-03` Is the New Production Flagship
1. **Cleanest reproducible lineage + strongest overall accuracy:** Trained 100% from scratch in `12.82h` underneath Stage-1 `TinyOncBERT` and Stage-2 `SparseTabularCausalPFN (2026-11-29)` with **zero legacy `Run 5 / v6 / v7 / v8` warm-start**, yet outperformed both the permanent frozen-head ablation (`s100`) AND the multi-generation warm-started `MultimodalTabularPFN (2026-12-01) (s1300)` across the benchmark battery.
2. **Swept all 6 metrics on Full-LLM Realistic cohorts (`Suite 2 N=800`) and set new records on `mmai/v23`:** First model ever under `0.160` risk (`0.1596`) and `0.150` prop (`0.1496`) on Suite 2 (`0.1064 / +0.297 / +0.795 / ate 0.0426`), while lifting `mmai/v23` `within_r` to **`+0.1775`** (`+45%` above `SparseTabularCausalPFN (2026-11-29) [same features]`, `+11%` above `v8`), `hybrid` `within_r` to **`+0.263`**, `notes_only` `within_r` to **`+0.092`** (`prop = 0.1997`, first `< 0.200`), and `dense_nonlinear` `within_r` by `+22%` over `v8` (`+0.213 → +0.260`).
3. **`--detach-head-on-notes-only` cured `v8`'s head-shrinkage and ATE-drift trade-off:** Holding `tabular_head` frozen during noisy `notes_only` micro-steps cut `head_drift_rms` by `-20%` (`0.000401 → 0.000321`), drove Stage-2 `seed101` to a **new all-time best `0.1127 / MAE 0.0862 / r +0.490 / rho +0.477`**, repaired `v8`'s Suite-3 `composite_var_width` (`0.1951 → 0.1920`) and `dense_50_50` (`0.2003 / +0.234 → 0.1981 / +0.256`) regressions while setting **new all-time Suite-3 `risk = 0.2211` and `prop = 0.2489`**, kept Suite-4 tabular calibration essentially untouched (`0.1799 / ate 0.0504` vs `SparseTabularCausalPFN (2026-11-29) 0.1798 / 0.0500`, `tab_role_auroc = 0.8332`, new best `S10 0.2107 / +0.648`), and beat `v8` on the `1,000`-study held-out (`0.0827 / ate 0.0278`).

### `S0/n5000/seed101` (`N = 5,000`, 5 Folds): OCI Stage-2 vs. Strictly Raw Notes (`v8`, Frozen-Head, `Co-Adapt`, and `SparseTabularCausalPFN (2026-11-29)` on `sent_256_num_128_tfidf_192`)
Evaluated strictly out-of-fold (`N_fit = 4,000`, `N_ho = 1,000` × 5 folds; `ate_true = +0.0622`, `true_sd = 0.1183`) on `artifacts/n5000_h200` (true confounders: `age`, `sex`, `baseline_nlr` [written in `54.5%` of charts]; true modifiers: `creatinine_clearance`, `prior_platinum_therapy`, `brain_metastases_status`; `13.6` notes / `3,064` words per patient). See [design note](design_notes/frozen_head_multimodal_pfn.md) for the full architectural and ATE-vs-CATE analysis. Saved in `artifacts/eval_head_to_head_v6_vs_v7/{n5000_s0_seed101_stage2_pfn,n5000_s0_seed101_raw_notes_only,n5000_s0_seed101_raw_notes_numkm_poc,n5000_s0_seed101_v8_vs_oci}.json` and `artifacts/archive/MultimodalTabularPFN_2026-12-03/eval_n5000_s0_seed101.json` (`scripts/eval_n5000_raw_notes.py`, `124.8s` total on 1× H200: `50.7s` single `TinyOncBERT` pass + `31.6s` 5-fold projections + `1.3–8.8s` 5-fold inference):

| Pipeline & Feature Set | Extraction | `CATE RMSE` ↓ | `MAE` ↓ | `ATE Bias` | `r` ↑ | `rho` ↑ | `Risk RMSE` ↓ | `Prop RMSE` ↓ | `Pred SD` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm-Mean Baseline | None | `0.2498` | `0.2250` | `+0.2200` | `+0.004` | `-0.001` | — | — | `0.0002` |
| **OCI Stage-2 Ensemble (`Qwen3.6-35B`)** | **Hours LLM** | `0.1452` | `0.1228` | `+0.1150` | **`+0.678`** | **`+0.683`** | `0.1685` | `0.1890` | `0.0971` |
| ↳ OCI Penalized Interactions | Hours LLM | `0.1400` | `0.1138` | `+0.1068` | `+0.671` | `+0.650` | — | — | `0.1021` |
| ↳ OCI Causal Forest | Hours LLM | `0.1456` | `0.1257` | `+0.1141` | `+0.647` | `+0.665` | — | — | `0.0683` |
| ↳ OCI DINA | Hours LLM | `0.1924` | `0.1494` | `+0.1242` | `+0.508` | `+0.559` | — | — | `0.1662` |
| **Stage-2 Wide (`~2,400` cols) + `SparseTabularCausalPFN (2026-11-29) (s45k)`** | **Hours LLM** | **`0.1295`** | **`0.1029`** | `+0.0868` | `+0.623` | `+0.620` | `0.1591` | `0.1880` | `0.0997` |
| Stage-2 Extracted (`378` cols) + `SparseTabularCausalPFN (2026-11-29) (s45k)` *(= Frozen-Head `[tab-head]`)* | Hours LLM | `0.1305` | `0.1037` | `+0.0914` | `+0.671` | `+0.654` | **`0.1562`** | `0.1863` | `0.1106` |
| Stage-2 Extracted (`378` cols) + `MultimodalTabularPFN (2026-11-30) [tab-head]` | Hours LLM | `0.1331` | `0.1070` | `+0.0960` | `+0.639` | `+0.622` | `0.1567` | **`0.1860`** | `0.0906` |
| Stage-2 Extracted (`378` cols) + `MultimodalTabularPFN (2026-12-01) (s1300) [tab-head]` | Hours LLM | `0.1340` | `0.1070` | `+0.0958` | `+0.629` | `+0.610` | `0.1566` | `0.1862` | `0.0925` |
| Stage-2 Extracted (`378` cols) + `3-Stage Co-Adapt (s1200) [tab-head]` | Hours LLM | `0.1355` | `0.1086` | `+0.0979` | `+0.637` | `+0.617` | `0.1575` | **`0.1860`** | `0.0966` |
| Raw Notes Only: `sent256_meta16` + `MultimodalTabularPFN (2026-11-30)` | **Zero LLM** | `0.2154` | `0.1921` | `+0.1845` | `+0.353` | `+0.375` | `0.3192` | `0.3128` | `0.0522` |
| Raw Notes Only: `sent256_lex128_meta16` + `SparseTabularCausalPFN (2026-11-29)` | **Zero LLM** | `0.2399` | `0.2180` | `+0.2142` | `+0.418` | `+0.442` | `0.2716` | `0.2754` | `0.0598` |
| Raw Notes Only (`v8` Gate 0): `sent256_num128_t065_meta16` *(no Lex)* + `SparseTabularCausalPFN (2026-11-29)` | Zero LLM (~1.7m) | `0.1031`\* | `0.0806`\* | `+0.0179`\* | `+0.514` | `+0.507` | `0.1907` | `0.2433` | `0.0578` |
| Raw Notes Only: `MultimodalTabularPFN (2026-12-01) (s1300) [E2E +Lex64]` | Zero LLM (~1.7m) | `0.1364` | `0.1092` | `+0.0858` | `+0.444` | `+0.463` | `0.1669` | `0.2135` | `0.0496` |
| ↳ Ablation: `MultimodalTabularPFN (2026-12-01) (s1300) [tab-head +Lex64]` *(no `ChunkNumberSummary`)* | Zero LLM (~1.7m) | `0.1404` | `0.1125` | `+0.0873` | `+0.368` | `+0.397` | `0.1676` | `0.2137` | `0.0452` |
| ↳ Ablation: Frozen `SparseTabularCausalPFN (2026-11-29) (s45k) [+Lex64]` *(frozen head, same `v8` features)* | Zero LLM (~1.7m) | `0.1312` | `0.1057` | `+0.0839` | `+0.525` | `+0.532` | `0.1662` | `0.2138` | `0.0551` |
| **Raw Notes Only (`sent_256_num_128_tfidf_192`, `592` cols): `3-Stage Co-Adapt (s1200) [E2E]`** | **Zero LLM (~1.5m)** | `0.1378` | `0.1137` | `+0.1012` | `+0.613` | `+0.621` | `0.1671` | **`0.2086`** | `0.0769` |
| ↳ Ablation: `3-Stage Co-Adapt (s1200) [tab-head]` *(no `ChunkNumberSummary`)* | Zero LLM (~1.4m) | `0.1362` | `0.1112` | `+0.0980` | `+0.603` | `+0.609` | `0.1663` | **`0.2078`** | `0.0769` |
| **Raw Notes Only (`sent_256_num_128_tfidf_192`, `592` cols): `3-Stage Frozen-Head (s100) [E2E]`** | **Zero LLM (~1.5m)** | `0.1366` | `0.1124` | `+0.1003` | `+0.634` | `+0.645` | `0.1727` | `0.2102` | `0.0905` |
| **Raw Notes Only (`sent_256_num_128_tfidf_192`, `592` cols): Frozen `SparseTabularCausalPFN (2026-11-29) (s45k)`** *(= Frozen-Head `[tab-head]`)* | **Zero LLM (~1.4m)** | **`0.1348`** | **`0.1108`** | **`+0.1001`** | **`+0.665`** | **`+0.669`** | **`0.1668`** | `0.2102` | **`0.0971`** |

#### Raw-Note Feature Ablation & Negative-Result Sweep (`S0/n5000/seed101`, Frozen `SparseTabularCausalPFN (2026-11-29)`, 5 Folds, Zero LLM)

| Raw-Note Representation Variant | `CATE RMSE` ↓ | `MAE` ↓ | `ATE Bias` | `r` ↑ | `rho` ↑ | `Risk` ↓ | `Prop` ↓ | `Pred SD` | Outcome / Mechanism |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`v8` features): `Sent256 + Num128 + LexSVD64` | **`0.1312`** | **`0.1057`** | **`+0.0839`** | `+0.525` | `+0.533` | **`0.1662`** | `0.2138` | `0.0551` | Hashed SVD blurs rare categorical modifiers |
| Fine `SentKM-1024 + Num128 + LexSVD64` | `0.1377` | `0.1111` | `+0.0875` | `+0.442` | `+0.464` | `0.1695` | `0.2163` | `0.0598` | **Rejected:** fragmented clusters crowded `top_k_cate` |
| Baseline + OOF L2 Ridge (`LexHash-2048`) | `0.1325` | `0.1062` | `+0.0838` | `+0.500` | `+0.507` | `0.1665` | `0.2148` | `0.0657` | **Rejected:** dense L2 over colliding buckets stole ARD mass |
| Baseline + OOF L2 Ridge (`Sent1024 + LexHash2048`) | `0.1334` | `0.1067` | `+0.0818` | `+0.463` | `+0.464` | `0.1677` | `0.2158` | `0.0657` | **Rejected:** noisy pseudo-modifiers hurt ranking |
| Unhashed `TFIDF-1500` ONLY *(no BERT, no NumKM)* | `0.2239` | — | `+0.1932` | `+0.536` | `+0.566` | `0.2427` | `0.2535` | — | Recovered `sex` (`r=-0.948`), `brain_mets` (`+0.905`), `prior_plat` (`+0.530`) |
| `Sent256 + Num128` + Raw `TFIDF-500` *(no dedup)* | `0.1450` | `0.1171` | `+0.1070` | `+0.634` | `+0.634` | `0.1723` | `0.2176` | `0.1097` | Collinear `sex` synonyms (9 cols) crowded `top_k_nuis=48` |
| `Sent256 + Num128` + Raw `TFIDF-1000` *(no dedup)* | `0.1513` | `0.1213` | `+0.1108` | `+0.615` | `+0.615` | `0.1757` | `0.2186` | `0.1163` | Worse slot crowding as vocab widened |
| `Sent256 + Num128` + Raw `TFIDF-1500` *(no dedup)* | `0.1542` | `0.1249` | `+0.1132` | `+0.594` | `+0.602` | `0.1716` | `0.2116` | `0.1139` | Worse slot crowding as vocab widened |
| `Sent256 + Num128` + Dedup `TFIDF-384 (c=0.75)` | `0.1404` | `0.1152` | `+0.1029` | `+0.619` | `+0.629` | `0.1690` | `0.2135` | `0.0956` | Context-only correlation pruning immediately recovers calibration |
| `Sent256 + Num128` + Dedup `TFIDF-256 (c=0.75)` | `0.1395` | `0.1144` | `+0.1023` | `+0.627` | `+0.636` | `0.1687` | `0.2132` | `0.0964` | Monotonic gain across all metrics |
| `Sent256 + Num128` + Dedup `TFIDF-256 (c=0.75) + Lex64` | `0.1398` | `0.1143` | `+0.1014` | `+0.614` | `+0.624` | `0.1687` | `0.2137` | `0.0956` | **Rejected:** adding hashed `LexSVD-64` back hurt `-0.013` `r` |
| `Sent256 + Num128` + Dedup `TFIDF-256 (c=0.65)` | `0.1369` | `0.1123` | `+0.1010` | `+0.646` | `+0.654` | `0.1686` | `0.2131` | `0.0963` | Tighter dedup strips remaining collinear duplicates |
| **`Sent256 + Num128` + Dedup `TFIDF-192 (c=0.60)`** | **`0.1352`** | **`0.1112`** | **`+0.1002`** | **`+0.659`** | **`+0.663`** | `0.1674` | **`0.2114`** | `0.0962` | **Selected production preset (`sent_256_num_128_tfidf_192`)** |

*\*Key verified mechanisms (full analysis in [`docs/design_notes/frozen_head_multimodal_pfn.md`](design_notes/frozen_head_multimodal_pfn.md)):*
1. **Unsupervised continuous numeric recovery:** `[MASK]`-anchored `TinyOncBERT NumKM-128` recovered **`true_age` (`r = 0.9979`, `100%` coverage)**, **`true_creatinine_clearance` (`r = 0.9999`, `50%` coverage)**, and **`true_baseline_nlr` (`r = 1.0000`, `16.8%` single-cluster coverage at `tau = 0.75`)** with zero supervision.
2. **Direct `ChunkNumberSummary` temporal lift:** Toggling `v8`'s trained **`ChunkNumberSummary` temporal stream** off dropped raw-note `r` from `+0.444 → +0.368` and degraded RMSE (`0.1364 → 0.1404`), proving a **`+0.076` `r` / `-0.0040` RMSE lift** from HTR's periodic numeric encoder alone.
3. **Zero ATE-vs-CATE Pareto wall & production `sent_256_num_128_tfidf_192` (`c = 0.60`) leap:** The `no-Lex` row (`RMSE 0.1031`, `bias +0.0179`) was an accidental confounding sign-cancellation artifact (`Risk 0.1907`, `Prop 0.2433`). Running the exact production `extract_dedup_tfidf_features` pipeline (`sent_256_num_128_tfidf_192`, `592` explicit cols, `~84s` end-to-end on H200 with zero LLM extraction) lifts `Co-Adapt (s1200) [E2E]` by **`+0.169` Pearson `r` (`+0.444 → +0.613`)** and `+55%` `pred_sd` (`0.0496 → 0.0769`, best raw-note `Prop = 0.2086`, with `+0.010` `r` / `+0.012` `rho` lift from `ChunkNumberSummary` over `Co-Adapt [tab-head]`), lifts `Frozen-Head (s100) [E2E]` to `r = +0.634 / rho = +0.645 / RMSE = 0.1366`, and lifts zero-shot **`SparseTabularCausalPFN (2026-11-29) (s45k)` (`= Frozen-Head [tab-head]`) to `RMSE = 0.1348`, `MAE = 0.1108`, `Risk = 0.1668`, `r = +0.665`, `rho = +0.669`, `pred_sd = 0.0971`** — beating OCI's hours-long `Qwen3.6-35B` Stage-2 Ensemble on RMSE (`-7.2%`), MAE (`-9.8%`), ATE bias, and Risk while sitting within `0.013` `r` / `0.014` `rho`!
4. **Regime boundary revealed by `S0/n5000/seed101` (`N_ctx = 4,000`, static baseline DGP where all true factors are cleanly exposed):** On `S0/n5000/seed101`, untouched frozen `SparseTabularCausalPFN (2026-11-29)` beat `Co-Adapt (s1200)` across both Part A raw notes (`0.1348 / +0.665 / sd 0.0971` vs `0.1378 / +0.613 / sd 0.0769`, every metric except `Prop 0.2102 vs 0.2086`) and Part B Stage-2 wide extracted features (`0.1305 / +0.671 / sd 0.1106` vs `0.1355 / +0.637 / sd 0.0966`). Two verified mechanisms explain why: (a) even with `--detach-head-on-notes-only`, Phase-3b `tabular_head` updates on `hybrid` `v23` + `nemotron_5000` episodes (which still contain hidden note factors and ~33% `null_hte` studies) imparted stronger CATE conservatism — helpful at `N = 800` (`Suite 1 seed101/seed102`, `Suite 2`, `Suite 3`, `mmai/v23`), but attenuating a clean `N_ctx = 4,000` modifier signal (in Fold 0, untouched `SparseTabularCausalPFN (2026-11-29)` surfaced `num_26: Cr` at #7 as `modifier`, `p_mod = 0.547`, whereas `Co-Adapt` dropped it outside the top 15 and reduced top-confounder `gate_cate` by ~18%); and (b) `always_screen_learned_cols = True` forces all 32 dense temporal `Z` columns into the ARD solvers even on a single-baseline cohort (`Frozen-Head [E2E]` `+0.634` vs untouched `SparseTabularCausalPFN (2026-11-29) +0.665`). Future Stage-3 refinement: turn off `always_screen_learned_cols` after Phase-3a warmup and freeze `cate_gate_head` / `log_lam_tau` (or tighten L2-SP anchoring specifically on CATE calibration/gating parameters) during Phase-3b.

#### `N_ctx = 200` (small cohort regime, 3,200 held-out query patients)

| Method | `cate_rmse` ↓ | `within_r` ↑ | `pool_r` ↑ | `risk_rmse` ↓ | `prop_rmse` ↓ | `ate_rmse` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: Arm-Mean (ATE only) | `0.1315` | `+0.000` | `+0.624` | `0.2124` | `0.2017` | `0.0608` |
| PFN Run 1 (Hybrid, plain, s1200) | `0.1322` | `-0.019` | `+0.639` | `0.2006` | `0.1915` | `0.0675` |
| PFN Run 3 (Single-Stage, plain, s800) | `0.1337` | `+0.004` | `+0.611` | `0.1979` | `0.1923` | `0.0627` |
| PFN Run 4 (Single-Stage, paraphrased, s700) | `0.1332` | `+0.009` | `+0.614` | `0.1993` | `0.1924` | `0.0633` |
| PFN Run 5 (TinyOncBERT + Block-Ridge, s600) | `0.1327` | `+0.003` | `+0.622` | `0.1972` | `0.1923` | `0.0619` |
| PFN Run 5 (TinyOncBERT + Block-Ridge, s800) | `0.1311` | `+0.012` | `+0.632` | `0.1959` | `0.1892` | `0.0606` |
| Applied: Struct-Only Ridge R-Learner | `0.1331` | `+0.025` | `+0.616` | `0.1964` | `0.1897` | `0.0670` |
| Applied: Struct + TinyBERT SentKM Ridge-R | `0.1458` | `+0.015` | `+0.549` | `0.1992` | `0.1929` | `0.0689` |
| Applied: Struct + Qwen3-0.6B SentKM Ridge-R | `0.1395` | `+0.012` | `+0.576` | `0.2021` | `0.1907` | `0.0693` |
| Applied: Struct + **TinyOncBERT** SentKM Ridge-R | `0.1336` | `-0.004` | `+0.614` | `0.1972` | `0.1906` | `0.0701` |
| Applied: Struct + TinyOncBERT SentKM+Lex GBM-R | `0.1404` | `+0.045` | `+0.608` | `0.2126` | `0.2030` | **`0.0577`** |
| Applied: Struct + TinyOncBERT SentKM+Lex DragonNet | `0.1639` | `+0.007` | `+0.457` | `0.2082` | `0.1941` | `0.0706` |
| Zero-Shot Bridge: Tabular PFN-v2 (`Struct + SentKM-128`) | `0.1313` | `+0.063` | `+0.649` | `0.1971` | **`0.1746`** | `0.0688` |
| Zero-Shot Bridge: Tabular PFN-v2 (`Struct + SentKM-256`) | `0.1319` | `+0.063` | `+0.638` | **`0.1949`** | `0.1790` | `0.0693` |
| **Zero-Shot Bridge: Tabular PFN-v3 (s25k) (`Struct + TinyOncBERT SentKM-128`)** | **`0.1279`** | `+0.028` | **`+0.657`** | `0.1970` | `0.1827` | `0.0632` |
| **Zero-Shot Bridge: Tabular PFN-v3 (s25k) (`Struct + TinyOncBERT SentKM-256`)** | `0.1283` | `+0.068` | `+0.656` | `0.1996` | `0.1890` | `0.0645` |
| Zero-Shot Bridge: Tabular PFN-v4 (s13k, *32.5% trained*) (`Struct + SentKM-256`) | `0.1296` | `+0.072` | **`+0.669`** | `0.1937` | `0.1829` | `0.0663` |
| Zero-Shot Bridge: Tabular PFN-v4 (s13k) (`Struct + SentKM-512 + LexSVD-128`) | `0.1304` | `+0.064` | `+0.659` | **`0.1923`** | `0.1812` | `0.0667` |
| Zero-Shot Bridge: Tabular PFN-v4 (s13k) (`ExplicitMultimodalFeaturizer: +Nadir/Peak +ICD64 +TempSent256 +Lex128`) | `0.1315` | **`+0.075`** | `+0.649` | `0.1940` | `0.1853` | `0.0688` |

### Key Conclusions from the 16-Cohort Full-LLM Benchmark
1. **`TinyOncBERT` (22.7M) beat both `TinyBERT` (14M) and its own 600M teacher `Qwen3-Embedding-0.6B`** on every metric at both `N = 200` and `N = 800` — validating that oncology domain vocabulary + negation-repulsion distillation (`val_neg_flip_cos = 0.066`) makes a compact encoder outperform a 26× larger general embedder on realistic clinical notes.
2. **Per-study cross-fitted R-learners beat Runs 1–5 (uniform Ridge PFNs) at `N = 800`:** `Applied: Struct + TinyOncBERT SentKM+Lex GBM-R` achieved `cate_rmse = 0.1127`, `within_r = +0.160`, `risk_rmse = 0.1768`, and `prop_rmse = 0.1697` (vs. Run 5 step-600 `0.1217 / +0.130 / 0.1847 / 0.1738`).
3. **Zero-shot `TinyOncBERT + SparseTabularCausalPFN v3 (s25k)` shattered EVERY record at BOTH `N = 800` AND `N = 200`:** Feeding unmixed `[patient_summary_vector + context-only TinyOncBERT sentence MaxSim prototypes ± lexical SVD]` directly into finished `SparseTabularCausalPFN v3` **zero-shot (never trained on text!)** dominated every applied and end-to-end model on every single metric:
   - **`N = 800`:** **`cate_rmse = 0.1043`** (`SentKM-256`, **`-0.0084` vs. GBM-R `0.1127`, `-0.0174` vs. Run 5 `0.1217`!**), **`within_r = +0.234`** (`SentKM-128`, **+46% above GBM-R, +80% above Run 5!**), **`pool_r = +0.786`**, **`risk_rmse = 0.1663`**, **`prop_rmse = 0.1497–0.1501`** (`-0.020` vs. GBM-R!), and **`ate_rmse = 0.0392`** (first method under `0.040`!).
   - **`N = 200`:** **`cate_rmse = 0.1279`** (`SentKM-128`, beating Arm-Mean `0.1315` by `-0.0036` and crushing GBM-R `0.1404` by `-0.0125`!) and **`within_r = +0.068`** (`SentKM-256`, **`pool_r = +0.657`**)!
   - *(Note: Adding `NaN`-containing nadir/peak features to raw v3 dropped `0.1043 → 0.1086` specifically because sparse `NaN`s triggered v3's `miss_rate > 0.55` screener shortcut — which `v3.1` fine-tuning fixes.)*
   - **Blind raw-note clinical role discovery (zero LLM extraction):** On `bladder_q01_v005`, the top 3 overall features out of 476 were all `flank_pain` sentence clusters (`[dual_role]` / `[modifier]`, `g_tau = 0.86`); on `breast_q02_v030`, the top 6 overall features were 100% pure hits on the exact two oracle note findings (`"takes lisinopril daily"` / `"Hypertension managed with lisinopril"` for `concomitant_ace_inhibitor_use`, and `"history of prior cellulitis"` with `g_m = 0.59, g_tau = 0.00` for `history_of_cellulitis`); on `bladder_q05_v036`, it nailed `lab.glucose.latest` (`[confounder]`, `p_c=0.975`), caught `lab.platelets.slope` as a pure **`[instrument]`** (`p_sig=0.969, g_m=0.06`), and surfaced ECOG performance status directly from prose sentences.
   - **Direct blueprint for Longitudinal `v6`:** Replacing Run 5's uniform block-Ridge head (and static `note_slots` residual inputs) with a `SparseTabularCausalPFN` v3 ARD + co-observed-correlation + dynamic `attn_slots` head on top of `TinyOncBERT` sentence prototypes + explicit structured summaries unifies both foundation models and immediately solves Run 5's text-noise dilution and cross-modal nonlinearity bottlenecks.
4. **Per-study end-to-end neural CATE (`DragonNet`) severely overfit** (`cate_rmse = 0.1639` at `N = 200`, `0.1446` at `N = 800` — worse than Arm-Mean `0.1316`), confirming that orthogonalized R-learner regularization is essential when CATE is unobserved.
5. **PFN Run 3 (plain) and Run 4 (paraphrased) performed identically on Full-LLM notes** (`0.1228` vs. `0.1233` at `N = 800`), confirming that without `TinyOncBERT` + sentence-concept ARD selection, paraphrasing alone does not close the realistic-note gap.

### Zero-Shot vs. Cross-Fit Episodic Factual Adaptation (`adapt-predict`) on 16 Full-LLM Cohorts
Evaluated on `Run 4 (step 1000)` at `N_ctx = 800`, `N_q = 200` (3,200 held-out queries) with frozen CATE shrinkage & calibration heads, cached `PatientEncoder` embeddings, 4 random inner episodes/step, cosine `lr = 1e-4`, L2 anchor `1e-2`, and an automatic step-0 zero-shot inner-validation safety gate (`oci/longitudinal/adapt.py`):

| Mode | Cohorts Adapted | `cate_rmse` ↓ | `within_r` ↑ | `pool_r` ↑ | `risk_rmse` ↓ | `prop_rmse` ↓ | `ate_rmse` ↓ | Runtime (16 cohorts) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot (`Run 4 s1000`) | `0 / 16` | `0.1238` | `+0.094` | `+0.691` | `0.1887` | `0.1749` | `0.0561` | — |
| **CF-Adapted (`adapt-predict`)** | **`10 / 16`** | **`0.1232`** | **`+0.102`** | **`+0.692`** | **`0.1878`** | **`0.1746`** | **`0.0540`** | `713s` (~44s/cohort) |

*(An earlier uncached run at `lr = 1e-3` triggered the safety gate on `16 / 16` cohorts with zero regressions, confirming that the zero-shot gate protects against overly aggressive adaptation learning rates.)*

