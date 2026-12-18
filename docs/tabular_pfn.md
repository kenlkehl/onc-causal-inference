# Sparse Tabular CausalPFN (`oci.tabular_pfn`)

`oci.tabular_pfn` implements `SparseTabularCausalPFN`, a zero-shot causal foundation model for tabular studies with binary, continuous or restricted mean survival time outcomes. The production preset samples 80 to 20,000 context patients and 1 to 3,500 columns per study.

## Architecture Overview

Unlike vanilla TabPFN / CausalPFN architectures whose $O(N P^2)$ attention and dense L2 shrinkage degrade sharply when 90–99% of candidate columns are noise or Stage-1-induced instruments, `SparseTabularCausalPFN` uses a two-round sparse-gated orthogonalized architecture:

1. **Context-Only Standardization & $O(N \cdot P)$ Observational Column Statistics** (`_column_sufficient_stats`):
   Computes 24 (v1/v2) or 32 (v3–v5, adding smooth saturating $\tanh(1.5 X)$ and variance-gated missingness $M_c$ channels) strictly observational descriptors per column (propensity linear/quadratic $t$-stats, overall and arm-stratified outcome $t$-stats within $T=0$ and $T=1$, arm-difference interaction $z$-stats, missingness rate, smooth $C^\infty$ distributional shape, cohort scale $\log N, \log P$, and fast redundancy/collinearity proxies against the top-32 signal columns). Because pure instruments show strong $T$ association but near-zero within-arm $Y$ association, the model sees the instrument signature on step 0.
2. **$O(P)$ Column Role Encoder & Round-1 Top-$K_{\text{nuis}}$ Correlation-Biased Attention**:
   A permutation-equivariant DeepSets encoder screens all $P$ columns and selects the top-$K_{\text{nuis}}$ (`64` v1 → `128` v3/v4 → `160` v5) nuisance candidates. Pairwise column self-attention biased by the empirical correlation matrix (`6`-d pairwise-complete co-observed correlation + overlap in v3+) resolves collinear/fragmented duplicates and outputs soft ARD spike-and-slab gates $(g_e, g_{e_r}, g_m)$ — with exact zero `prop_loss` gradient into decoupled R-learner propensity $g_{e_r}$ (`--decouple-rlearner-propensity`) — plus symmetric pairwise interaction gates (`pair_top_k=16→20` in v4/v5), feeding exact differentiable closed-form LOO-CV Ridge fits for $\hat{e}^{(-i)}$, $\hat{e}_r^{(-i)}$, and $\hat{m}^{(-i)}$.
3. **Round-2 All-$P$ Adjusted Robinson & Epistasis Scans + ARD R-Learner**:
   Using the Round-1 adjusted residuals $(T - \hat{e}_r^{(-i)}, Y - \hat{m}^{(-i)})$, the model scans **all $P$ columns** for 1D adjusted Robinson interaction scores, adds an exact $O(8 N P)$ centered confounder-modulated `C × M` scan (`--use-v4-interactions`), and in **v5 (`--use-v5-epistasis`)** runs a memory-bounded exact tiled all-pairs symmetric Robinson epistasis scan (`_robinson_epistasis_all_pairs`, `ROB_STAT_DIM = 20`) over all $P(P-1)/2$ pairs with smooth orthogonal deduplication $\sqrt{1 - \rho^2}$ and Bonferroni excess calibration $\operatorname{softplus}(\max |Z| - \sqrt{4\log P})$. This rescues strictly pure `M₁ × M₂` crossover epistasis (zero main effects on $T$, $Y$, or 1D HTE), refines 6-class Bayesian role posteriors (`noise`, `instrument`, `prognostic`, `confounder`, `modifier`, `dual_role`), promotes masked modifiers into top-$K_{\text{cate}}$ (`48` → `96` → `128`), and injects top-node pairs (`pair_top_k`) plus up to `--epi-pair-k` (default `32`) globally discovered pure-epistatic pairs directly into the differentiable LOO-CV Robinson R-learner.
4. **Residual Two-Way TabPFN Study Layers & 129-Bin Sinh Posterior Head**:
   Two-way alternating feature-slot and context-sample attention layers (`2L/128W/16S` v1 → `8L/320W/40S` v4 → **`8L/320W/64S` v5** with detached dense-confounder slot boost and automatic gradient checkpointing above `N_ctx = 1,200`) refine arbitrary higher-order interactions and calibrate arm-specific risk means, epistemic SDs, and propensity logits.

## Training study distribution

The default training recipe uses the [unified generator](unified_prior.md)
for binary, continuous and restricted mean survival time outcomes.
The [online teacher](unified_prior.md#online-teaching) can adjust the
distribution during training. The two replay sections below describe
archived controls. See [Usage](#usage) for the active recipe.

## Historical replay of the eight families

Use `--historical-families` or a dated preset to select these equations
in `oci/tabular_pfn/historical_families.py`.

Training draws log-uniform $N_{\text{ctx}} \in [80, 8{,}000]$ and $P \in [20, 3{,}500]$ from a de-aliased 8-family mixture prior with real Stage-1 LLM extraction pathologies, rich higher-order interactions, dense polygenic/multi-biomarker regimes, and exhaustive informative/non-informative presence dynamics (`SparseTabularCausalPFN_2026-12-09` default weights `(0.14, 0.08, 0.14, 0.14, 0.12, 0.12, 0.12, 0.14)`):

1. **`sparse_oci` (14%):** High-dimensional sparse & dense (`--dense-conf-prob 0.30`: `12–42` confounders + `4–26` modifiers) all-evidence tables with mixed clinical types (binary, ordinal, Gaussian, log-normal, heavy-tailed Student-$t$ lab outliers, zero-inflated utilization counts), multi-level Dirichlet one-hot categorical blocks, strong pure instruments, collinear noisy proxies, rich nonlinearities (including non-monotonic clinical reference bands and asymmetric sigmoids) + `C×C`, `C×M`, and `M×M` interactions (`20%` pure-epistatic HTE), optional unmeasured confounding (Z-bias on instruments), Stage-1 LLM extraction noise, MCAR/MAR/**MNAR** + 3-state EHR documentation, occasional RCTs (8%), 25% strictly null-HTE studies, and both `logOR` and bounded additive `RD` scales.
2. **`reequation_calc` (8%):** Vectorized implementation of OCI's `synthetic_data/reequation.py` and `sample_size_calculator/engine.R` tabular DGP family with optional `C×C` and `C×M` interactions embedded in $P = 20\text{–}3{,}500$.
3. **`nemotron_design` (14%):** Direct tabular studies sampled strictly from the 4,000 `split == "train"` oncology designs in `synthetic_data/designs/nemotron_5000.json.gz` (plus clinical pairwise interactions) embedded in $P = 20\text{–}3{,}500$. The 1,000 `split == "held_out"` designs (including 3 unseen cancers) are strictly excluded from training and used automatically inside `evaluate`.
4. **`tree_subgroup` (14%):** Clinical decision-tree / multi-way biomarker rule-list subgroup DGP (depth 2–4 logical conjunctions including explicit `C×M` rules, crisp/soft cutoffs, piecewise subgroups).
5. **`causal_scm` (12%):** General layered nonlinear Structural Causal Model (DAG + 2-layer MLP treatment, outcome, and joint `C×M` HTE surfaces) with explicit observed-parent ($Z \to C \leftarrow W$) and latent-parent ($U_T \to C \leftarrow U_Y$) M-bias colliders, heavy tails, dense confounding, and near-positivity extremes.
6. **`interacting_clinical` (12%):** Interaction-heavy clinical & multimodal-embedding hybrid prior featuring coupled `C×C` propensity interactions, `P×C` outcome interactions, strong `C×M`/`P×M`/`M×M` HTE (`38%` pure-epistatic crossover HTE, half strictly pure `M₁ × M₂` with zero main effects on $T$ or $Y$), and in 50% of wide cohorts a bounded correlated cosine-MaxSim embedding block mimicking frozen clinical-text representations (`TinyOncBERT SentKM`).
7. **`universal_nonparametric` (12%):** Firewall-clean universal nonparametric, higher-order epistatic, and ultra-dense prior mixing four general function families distinct from `S10` benchmark equations — localized Gaussian/Laplace RBF kernel mixtures, 1-to-3-way MARS spline hinge products, 3-layer Swish residual neural fields, and orthogonalized 2-/3-way epistasis — across both sparse and ultra-dense (`15–42` confounders + `10–32` modifiers) regimes.
8. **`informative_presence_ehr` (14%, added `2026-12-09`):** Exhaustive EHR missingness, burstiness, dropout, and SES/access-collider prior spanning `1–5` observed modality blocks (including single-modality PRO-only tables), pairing MCAR spacing with `Burden → Density/Burst ← Access` colliders and informative presence/dropout patterns whose associations with $T$, $Y_0$, and $\tau(x)$ cover diverse nonlinear shapes (`linear`, `quadratic`, `tanh`, `hinge`, `step`, `band`) and pairwise interactions/conjunctions with clinical covariates. With `presence_modality_blocks` (`--presence-modality-blocks`, set by the `SparseTabularCausalPFN_2026-12-09` preset), each study samples `1–5` of the five modalities (`notes`, `labs`, `vitals`, `encounters`, `pros`; about 4% of the family's studies are PRO-only) and only those blocks have columns: `1–4` clinical and `1–3` within-modality presence columns per block (no acute-burst column on PROs), `0–2` cross-modal burst columns when two or more blocks are present, and SES/access proxies only when notes or encounters are present. Every causal term comes from a present block (the family adds no block-less padding instruments). Absent blocks appear only as optional all-zero columns, and presence/count and absent-block columns are never masked: a zero count is an observed zero. Clinical, SES/access, and padding columns keep their missingness. `meta` records `modality_blocks`, `presence_kinds`, and per-column `column_groups`. With the setting off (the `PriorConfig` default), every study holds every column group whatever its block count, and the study-wide missingness can mask any column.
- **De-Aliased High-Missingness & Fragmented Stage-1 Synonym Clusters (applied across all 8 families, `55%`):** Splits both active and noise features into 2–6 synonymous opposite-polarity, coarsened, and partial-coverage (`NaN`-masked) columns alongside heavy-tailed EHR missingness up to `95%` so the model pools across fragmented Stage-1 extractions with zero missingness-rate shortcut.

## Historical replay of program libraries and small feature counts

With `--prior-library PATH` pointing to a `prior_library_v1` file, studies come from a frozen
*program library* instead of the family mixture above. A library is a JSON file (schema
`prior_library_v1`, normally `benchmarks/prior_rounds/library/round_NN.json`, with a rationale
`round_NN.md` beside it) that holds a hierarchical, simplicity-weighted grammar over causal
data-generating programs written in the shared language `causal_programs`
(`python -m causal_programs catalog`). Its top level mixes three kinds of draw by weight:

- **grammar programs**, sampled from complexity regimes whose Dirichlet production weights and
  beta-geometric counts make short programs likely without excluding deep ones;
- **named programs**, fixed programs with their own mass (small-P programs, and the held-out
  programs of earlier rounds once they are folded in);
- **legacy macros** `legacy:<family>`, one per family above, run with the training run's
  `PriorConfig` (feature count drawn as in the family prior).

Program and named studies are simulated at their own size, one column included, and then
padded with extra noise columns under the library's `padding` policy, so one library covers very
small and very large P. `small_p` records the targets for the share of studies with P ≤ 5 and
P ≤ 10 (`library_small_p_fractions`); `stream_b.library_prob` is the share of Stage-3 Stream-B
episodes that take their mechanism from the library ([longitudinal model](longitudinal_model.md)).
The optional `stream_c` section holds `record_program_prob`, the share of Stage-3 Stream-C
episodes (rich-records corpora) that use a record program, and `record_programs`, a list of
`{"name", "weight", "program"}` entries: distinct non-empty names, positive weights, and valid
`causal_programs` programs of kind `record` with a `meta.tag`, no two with the same canonical
SHA-256 (`library_record_programs`); a positive share needs at least one entry, and a library
without the section has none. Tabular training and `sample_library_program` never draw them,
and a record-kind named program is refused: record programs enter a library only through
`stream_c`.
`plugins` lists the plugin directories whose operators the grammar or named programs use (each
`{"dir": PATH, "sha256": {FILE: HEX}}`, `dir` relative to the library file's directory, every
`.py` file listed); loading the library checks the hashes and registers the operators in every
process that loads it, training and prior workers alike, and an operator from an undeclared
plugin is an error. The library hash is the SHA-256 of the file bytes. `train_args.json` and every checkpoint record
it (`prior_library_sha256`), and `resume` refuses a library whose bytes changed. Passing an
explicit `family` to `sample_tabular_study` (as `evaluate --family` does) still draws from that
legacy family. Libraries are written and frozen through the prior rounds
([prior rounds](prior_rounds.md)).

The round-1 library (`round_01.json`) puts 0.40 of its mass on grammar programs (simple,
medium, and complex regimes at 0.5, 0.3, and 0.2), 0.50 on the eight legacy families in the
proportions of `SparseTabularCausalPFN_2026-12-09`, and about 0.10 on seven named small-P
programs: one confounder; one confounder and one modifier; two of each; three of each; one
binary confounder; one continuous confounder with informative (MNAR) missingness read through
its missingness indicator; and one column in both roles. Program studies get no padding with
probability 0.65 and otherwise a log-uniform number of extra noise columns up to 3,500. About
17% of its studies have P ≤ 5 and 29% P ≤ 10 (median 57).

**Small-P model settings.** `TabularModelConfig.small_p_fixes` (`--small-p-fixes`, off by
default; on in `SparseTabularCausalPFN_programs_round01`) changes three column computations and
the role calibration for tables with few columns:

| Setting off (legacy) | Setting on |
|---|---|
| `mean_top3_corr` averages three slots, including the column's own masked zero | averages over min(3, P − 1) other columns (0 when P = 1) |
| A column constant when observed is inactive, missingness channel `M_c` included | it stays active when its missingness varies (`active_col`): `M_c`, its statistics, and its screening slots are kept, and its value-shape descriptors are zeroed |
| On two-valued columns the linear and saturating channels duplicate each other | the saturating channel is zeroed on columns with at most two context values (`xsat_valid`) |
| Normalized Saerens EM role calibration at every P | skipped below `small_p_em_min_features` (8) columns |

With the setting off, outputs match the archived golden fixture bit for bit; a checkpoint
trained with it on is format 2. `TabularPreprocessor.for_model_config(cfg)` builds the
preprocessor a model expects: for `small_p_fixes` models it turns on `keep_presence_only_columns`
(a numeric column constant when observed but sometimes missing becomes a `<col>__present`
indicator instead of being dropped, so a one-column table with informative missingness still
fits) and `drop_reference_level` (a two-level categorical keeps one dummy). `predict` and the
evaluation adapters use it.

**Warm start.** `train --init-from RUN_DIR_OR_CHECKPOINT` loads the weights of another run's
final `checkpoint.pt` (or the named checkpoint file) into a new run whose model config comes from
its own preset and flags, with a fresh optimizer. Numerical settings such as `small_p_fixes`,
`loo_mode`, and `zero_x2_binary` therefore follow the new run. Checkpoints whose weight shapes
differ are refused with the mismatched tensors listed, and `train_args.json` records the source
(`init_from`: path, SHA-256, step).

**Monitoring.** With a library, `metrics.jsonl` adds flattened per-family keys
(`by_family/<family>/<metric>`, families `program`, `named:<label>`, and the legacy names) and
feature-count buckets (`by_p/<bucket>/<metric>` for P ≤ 5, 6–20, 21–200, and > 200), and an
`eval_smallp_*` monitor scores 32 studies with P ≤ 5 on the tier registry's `selection` seeds.
`null_hte_cate_rmse`, `non_null_cate_rmse`, and `within_study_cate_pearson` group studies by the
structural flag `is_structural_constant` (historical fallback `is_null_hte`). A constant log odds
ratio counts as structurally constant even when risk differences vary. Unified `is_null_hte` describes
realized constancy on the prediction scale. For binary outcomes the `rd_*` keys group studies on the
risk-difference scale as `oci.evaluation.cate_metrics` does (null when the query true-ITE SD is at
most `NULL_TOL`; a collapsed prediction on a non-null study scores a correlation of 0):
`rd_null_studies`, `rd_null_cate_rmse`, `rd_non_null_cate_rmse`, `rd_null_false_het_sd`,
`rd_within_study_cate_pearson` (also per family and P bucket), `rd_collapsed_studies`, and
`null_hte_studies` with `null_hte_rd_varying_studies` (flagged studies whose risk differences
vary).

## Usage

### Train the tabular model

```bash
python -m oci.tabular_pfn.cli train --run-dir RUN_DIR --preset SparseTabularCausalPFN --num-workers 12 --device cuda
```

The default is the experimental fixed [v4 distribution](unified_prior.md).
Training records the generator and library hashes, numerical policy and overrides.
`SparseTabularCausalPFN_unified` is a compatibility spelling for the same preset.
Resuming requires the same generator and library. Use a fresh run directory
when either changes.

Training (`run_tabular_training`, and `train_multimodal_pfn` for Stage-3 models) first turns off
PyTorch's cuDNN scaled-dot-product-attention backend (`disable_cudnn_attention`). With PyTorch 2.15
and cuDNN 9.26 on an H200, every training episode whose attention ran on it kept about 13 MB of host
memory, which filled a 100 GiB job in about four hours; the flash and memory-efficient backends
compute the same attention and were faster here. Prediction and evaluation leave the setting alone.

Every evaluation (`--eval-every`) scores `--eval-studies` held-out prior studies at
`--eval-context-size` rows (the tier registry's first `selection` seeds) and, with a program
library, the small-P monitor (`eval_smallp_*` keys). `--eval-large-context-size N` with
`--eval-large-studies K` (both 0, off, by default; K at most 128) adds K studies at N rows on
`selection` seeds 384 onward, logged as `eval_large_*` keys: the model's behavior at the largest
contexts it trains on. Runs recorded before these keys existed resume with them off.

Context-row attention grows with the square of the context size, so raise `--context-size` only
after `scripts/profile_pfn_context_scaling.py tabular --out DIR` on the training GPU: per context
size and feature count it records one study's synthesis time, one training pass (time and peak
GPU memory), one cross-fitted inference, and host memory, and projects seconds per step and wall
time under the preset's log-uniform context distribution.

### Numerical settings and presets

Two `TabularModelConfig` fields control the leave-one-out ridges and the squared channel. Their
defaults keep the legacy behaviour, so an archived format-1 checkpoint saved without them predicts
exactly as before (`tests/fixtures/tabular_pfn_legacy_golden.pt`):

| Field (flag) | Legacy default | Fixed setting |
|---|---|---|
| `loo_mode` (`--loo-mode`) | `clamp_legacy`: primal hat diagonal with `1 - h` clamped | `exact`: exact leave-one-out residuals in fp64 (dual form when columns >= rows, primal otherwise, no clamp) |
| `loo_max_leverage` (`--loo-max-leverage`) | `0.98` (used only by `exact`) | Penalties whose largest leverage exceeds it leave the LOO-CV blend (none do when all exceed it) |
| `zero_x2_binary` (`--zero-x2-binary`) | off | The squared channel is zeroed on columns with at most two distinct context values (mask computed on context rows at conditioning time) |

A checkpoint trained with either fix on (or with `small_p_fixes`, described above) is saved as format 2 (`format_version`); archived ones are
format 1. Named recipes live in `oci/tabular_pfn/presets.py`:

| Preset | Recipe |
|---|---|
| `SparseTabularCausalPFN` | Unified study distribution, 50% binary, 25% continuous, 25% RMST, 45,000 steps, mixed ridge, FP32 evaluation and 50% role hints |
| `SparseTabularCausalPFN_programs_round01` | The `SparseTabularCausalPFN_2026-12-09` model settings with `small_p_fixes=True` and its run settings except context sizes: `context_size` 20,000 (log-uniform from 80, so each episode's context-row attention costs up to 6.25 times an 8,000-row one) and a 20,000-row monitor (`eval_large_context_size` 20,000, `eval_large_studies` 8), trained on the round-1 program library (`benchmarks/prior_rounds/library/round_01.json`; legacy macros use the 2026-12-09 prior settings). Run directory `artifacts/prior_rounds/round_01/SparseTabularCausalPFN_programs_round01` (`scripts/train_programs_round.sh`). Evaluates final `checkpoint.pt` directly |
| `SparseTabularCausalPFN_2026-12-09` | Archived 8-family prior (`informative_presence_ehr` added, `presence_modality_blocks=True`), exact fp64 LOO ridge (`loo_max_leverage=0.98`), `zero_x2_binary=True`, 45,000 steps, seed 42 ([pre-registration](design_notes/pfn_sealed_preregistration_2026-12-09.md)). Evaluates final `checkpoint.pt` directly |
| `SparseTabularCausalPFN_2026-12-08` | Archived 7-family recipe with exact fp64 LOO ridge and `zero_x2_binary=True` |
| `SparseTabularCausalPFN_2026-11-29` | Archived 7-family recipe, 45,000 steps, seed 42, legacy clamped LOO numerics |

### Zero-Shot Prediction + Calibrated Feature Role Report on Any Tabular Cohort
```bash
# Out-of-fold zero-shot predictions for every patient in a Stage-2 cohort (5-fold cross-fitted)
# Supports .json or .csv for --role-report and prints top confounders, modifiers, & instruments
python -m oci.tabular_pfn.cli predict \
  --run-dir artifacts/SparseTabularCausalPFN_2026-12-09 \
  --context path/to/stage2_catalog.parquet \
  --cv-folds 5 \
  --output predictions.parquet \
  --role-report feature_roles.csv
```
(You can also pass explicit `--context` + `--queries` tables, `--context-size K` for a single holdout split, or `--print-roles` to display the summary table without writing a file. By default, role probabilities are calibrated to the cohort's empirical sparsity via Normalized Saerens EM.)

`TabularPreprocessor` automatically handles mixed numeric, binary, categorical, and 3-state EHR missingness (`not_documented` vs. `documented_unknown`) strictly fitted on context rows with zero query or oracle leakage.

Add `--ci-resamples 1000 --ci-level 0.95 --ci-seed 42` to estimate
[patient-level intervals](patient_intervals.md) for both arm means and
the treatment effect. In cross-validation each draw uses only the context
of the corresponding fold. The intervals measure context sampling
variability with fixed model weights.

### Feature Role Report & CLI Reference

Every column in `--role-report` (`.csv` or `.json`) reports:
- **Calibrated role probabilities** (adjusted from the 50/50 balanced training prior to the cohort's empirical sparsity via Normalized Saerens EM, preserving exact rank order): `p_signal` ($1 - p_{\text{noise}}$), `p_any_confounder` ($p_{\text{confounder}} + p_{\text{dual\_role}}$), `p_any_modifier` ($p_{\text{modifier}} + p_{\text{dual\_role}}$), plus all six individual probabilities (`p_noise`, `p_instrument`, `p_prognostic`, `p_confounder`, `p_modifier`, `p_dual_role`) and `predicted_role` (most likely non-noise role when `p_signal >= 0.50`, else `"noise"`).
- **Solver ARD gate weights** (`0.0–1.0`): `gate_propensity` ($g_e$), `gate_outcome` ($g_m$), and `gate_cate` ($g_\tau$) — the actual feature weights used by the differentiable LOO-CV nuisances and Robinson R-learner (`0.0` if filtered out before top-$K$).
- **Raw uncalibrated score**: `raw_signal_score` ($1 - p_{\text{noise}}^{\text{raw}}$).

Key CLI flags across subcommands (`python -m oci.tabular_pfn.cli {train,resume,evaluate,predict}`):
- `predict`: `--cv-folds K` (stratified out-of-fold predictions for all $N$ patients + fold-averaged role report), `--context-size K` or `--queries FILE`, `--role-report PATH.{csv,json}`, `--print-roles` (print summary without writing a file), `--role-summary-top-k 15` (`0` disables stdout table), `--uncalibrated-roles` (disable EM sparsity calibration), `--query-batch-size 512`, `--checkpoint {final,best}`.
- `evaluate`: `--num-features P`, `--family {all,sparse_oci,reequation_calc,nemotron_design,tree_subgroup,causal_scm,interacting_clinical,universal_nonparametric,informative_presence_ehr}` (always locks `nemotron_design` to the 1,000 `split == "held_out"` designs), `--no-baselines`, `--checkpoint {final,best}`. `evaluate` and `predict` load the final `checkpoint.pt` unless `--checkpoint best` asks for `best_checkpoint.pt` (used when present), as does `load_tabular_run` unless `prefer_best=True`. The prior comes from the checkpoint. Historical replay accepts `--min-features`, `--max-features`, `--null-hte-prob` and `--design-bank`. Unified evaluation raises `ValueError` for these overrides. Use `--num-features` for a fixed width. Without `--seed`, episodes use the tier registry's `validation_final` seeds (`benchmarks/pfn_tiers.json`); `--seed S` uses the development seeds `2*(S+i)+1` (always odd, so never a training episode). The output adds `episode_seeds` and a `harness` block scored by `oci/evaluation/cate_metrics.py` (equal study weights, cluster-bootstrap intervals) for the model, an arm-mean baseline, and the ridge R-learners. The training monitor scores the registry's `selection` seeds. See [Evaluating the causal foundation models](pfn_evaluation.md).
- `train` reads `--preset`, with explicit flags taking precedence. The mixed
  preset uses `--continuous-outcome-prob 0.25`, `--survival-outcome-prob 0.25`,
  `--survival-estimand rmst`, `--role-hint-prob 0.5`, `--ridge-precision mixed`
  and `--attention-precision fp32_eval`. The remaining studies have binary outcomes.
  `--prior-library PATH` selects the study distribution. `--outer-loop` enables
  the experimental teacher. `--historical-families` selects archived replay.
  Family weights and historical missingness and support overrides apply to
  replay. Unified runs read those design choices from the library.
  `--init-from` loads starting weights with a fresh optimizer.
  Run `python -m oci.tabular_pfn.cli train --help` for network dimensions,
  numerical options and machine settings. Each run writes `train_args.json`.
- `resume`: `--run-dir DIR --steps TOTAL_STEPS` resumes optimizer state, model config, and saved prior. A run trained with `--preset` resumes only with the same `--preset` (which then supplies `--steps` and the other training settings) and refuses training settings that differ from `train_args.json`, and a library whose SHA-256 differs from the recorded one.

## Proof-of-Concept Stress-Test Benchmark (`P = 50, 500, 2,000`)

Measured after a 6.1-minute, 500-step proof-of-concept training run (2.11M parameters, log-uniform `N_ctx = 80..1,200`, `P = 20..2,000`, 1× RTX A6000), evaluated across 48 held-out synthetic all-evidence studies per width (`N_ctx = 800`, `N_q = 128`, 25% strictly null-HTE, 70% strong instruments, collinear proxies, mixed types, MCAR/MAR missingness):

| Candidate Width `P` | **PFN `cate_rmse` ↓** | Arm-Mean ↓ | Dense Ridge-R ↓ | Screened-32 Ridge-R ↓ | Cross-Fit GBM-R ↓ | **PFN `within_r` ↑** (vs. Scr-32) | **PFN `null_rmse` ↓** | Signal / Modifier AUROC ↑ | `g_e` (Conf / Inst) | Median Infer / Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P = 50`** | **`0.1209`** | `0.1521` | `0.1639` | `0.1585` | `0.2325` | **`+0.473`** (`+0.391`) | `0.0724` | `0.838 / 0.806` | `0.59 / 0.43` | `20.5 ms` / `134 MB` |
| **`P = 500`** | **`0.1246`** | `0.1490` | `0.1480` | `0.1634` | `0.2392` | **`+0.440`** (`+0.324`) | `0.0765` | `0.872 / 0.878` | `0.53 / 0.33` | `22.0 ms` / `143 MB` |
| **`P = 2,000`** | **`0.1323`** | `0.1630` | `—` | `0.1467` | `0.2376` | **`+0.388`** (`+0.302`) | `0.0711` | **`0.863 / 0.866`** | **`0.42 / 0.29`** | **`27.5 ms` / `170 MB`** |

For the full architectural iteration history, bug-fix notes, 7-family zero-shot out-of-distribution transfer results, and H200 training run tracker, see [`docs/tabular_pfn_experiments.md`](tabular_pfn_experiments.md).
