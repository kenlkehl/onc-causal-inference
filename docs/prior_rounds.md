# Prior rounds: iterative training priors with rolling held-out mechanisms

The causal foundation models (`SparseTabularCausalPFN` and the Stage-3 `MultimodalTabularPFN`)
approximate the posterior under their training prior, so the prior is the model. The prior
rounds develop that prior iteratively and test it honestly:

- **The prior** is a frozen *program library*: a hierarchical, simplicity-weighted grammar over
  causal data-generating programs, mixed with fixed programs and the legacy tabular families
  ([tabular PFN](tabular_pfn.md)).
  Short programs are likely and long ones possible, so breadth costs little on simple studies.
- **Each round** freezes a library, trains the models on it, and scores them on mechanisms that a
  separate challenger wrote *after* the freeze without seeing the library: a visible val split
  for tuning and a sealed test split that is unsealed once per round. The round's mechanisms are
  then folded into the material later libraries may use.
- **A reserve** of mechanisms, written once by another isolated author, is scored by every round's
  models and stays sealed until the user asks to unseal it, giving a progress curve that no round
  has trained on.

The procedure is the `prior-rounds` skill (`.claude/skills/prior-rounds/SKILL.md`); the
protocol, endpoints, and pre-registration format are in
[the protocol note](design_notes/prior_rounds_protocol.md); everything runs through
`python -m oci.rounds` (`oci/rounds/`).

## The program language

`causal_programs/` (a numpy-only package beside `oci/`, imported by `oci` and `heldout_bench`
and importing neither) describes a causal data-generating program as JSON (`causal_program_v1`):
covariates (or the documented columns of existing patient records), roles, typed expression trees for treatment,
outcome, and effect, a link, and calibrated targets (treatment rate, control risk, effect regime).
The rounds use two kinds of program. **Tabular programs** (`kind: "tabular"`) simulate their
own patients: covariates, treatment, and outcome, down to one column; their **tabular cohorts**
are numeric tables without text, scored with the tabular model on raw columns. **Record
programs** (`kind: "record"`) simulate no patients: they assign a treatment and an outcome to the held-out benchmark's
rendered patient records from the records' documented columns; their **record cohorts** carry
the full records (notes and structured modalities) and are scored with both models and the explicit-feature
baselines. On the command line, `--kind record` submits one, and record cohorts
are the `heldout` part of `generate` and the `heldout` source of a methods file. The grammar
(`causal_grammar_v1`) gives every program an exact description length (DL) in bits, which the
rounds use as their novelty measure.

```bash
python -m causal_programs catalog            # language reference (operators, covariates, roles)
python -m causal_programs validate FILE [--observed-columns a,b] [--plugins DIR]
python -m causal_programs dl FILE --grammar GRAMMAR.json
```

Operator plugins (`--plugins DIR`) add operators for held-out programs. A plugin file may import
only `numpy`, `math`, `causal_programs.expr`, and `causal_programs.schema`, and is checked before
import (`causal_programs.plugins.check_plugin_source`: no attributes starting with `_`, no string
constants containing `__`, and no `format`/`format_map`). The check is a guard against accidents,
not a sandbox. An operator is registered once per process for the same file bytes; a library that
uses folded plugin operators lists their directories under `plugins`
([tabular PFN](tabular_pfn.md)), and `library check` and `library freeze` load the library as
training does.

## A round

| Step | Command | Gate |
|---|---|---|
| 1. Design the library (round 1 ships with the framework; later rounds: `library optimize`, and the prior designer for its review list) | `library optimize --round N` (see library optimize), or `barrier run --role prior-designer --round N` and `barrier apply --round N`; then `library check --round N`, `library profile --round N --against N-1` (see Library profile) | |
| 2. Commit and freeze it | `python -m oci.rounds library freeze --round N` | commit |
| 3. Train the tabular model, then Stage 3 | `ROUND=NN STAGE=both ./scripts/train_programs_round.sh` (on the GPU host) | GPU |
| 4. The held-out challenger writes and submits programs; close the round | `barrier run --role heldout-challenger --round N` (it runs `heldout submit`), `heldout remaining`, `heldout close --round N` | |
| 5. Generate cohorts | `generate --round N --split val`, `--split test` | LLM (rendering, once) |
| 6. Register the checkpoints (only checkpoints trained on the frozen round library), score val, and tune the baseline settings (see Baseline settings) | `register --round N --tabular RUN [--multimodal RUN]`, `evaluate --round N`, `scripts/tune_cate_baselines.py run --grid benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json` | GPU (explicit features), commit |
| 7. Pre-register, then seal the test split and the reserve | `prereg --round N`, `seal-run --round N --split test`, `--split reserve` | commit |
| 8. Unseal the round's test split | `unseal --round N` | |
| 9. Aggregate feedback (the designer report also writes the typed feedback for `library optimize`) | `report --audience designer`, `--audience challenger` | |
| 10. Fold the round's programs into `benchmarks/prior_rounds/burned/` | `fold --round N` | commit |
| 11. Progress table | `report --audience user` | |

The reserve is written once, after round 1's freeze (`reserve submit`, refused until then,
`reserve close`, `reserve generate`), and unsealed only with `unseal --reserve --confirm-reserve-unseal`. A pool
authored under a faulty rule can be discarded before anything is scored (`heldout reset --round
N --confirm-reset`, `reserve reset --confirm-reset`; a deviation in the protocol) and authored
again by a fresh session; the discarded specs move to the sealed root's `discarded/`. A frozen
library with nothing of its round submitted, trained, or scored can likewise be replaced
(`library reset --round N --confirm-reset`, then `library freeze` again; a deviation in the
protocol). Per-round
test results are development checkpoints; the reserve is the confirmatory measure. Round
1 trains from scratch (45,000 tabular steps, then 1,500 Stage-3 steps); later rounds warm-start
both models from the previous round (`TABULAR_INIT_FROM`, `MM_INIT_FROM`; about 10,000 tabular
steps; Stage 3 takes the round's new tabular head, which is also its L2-SP anchor, and the
previous round's temporal encoder), with a from-scratch rebuild every `rebuild_every_rounds`
rounds (`benchmarks/prior_rounds/program.json`). The warm-start Stage-2 learning rate is set
when round 2 is set up.

### Multi-GPU PFN training

See the [eight-GPU benchmark and checkpoint handoff](design_notes/tabular_pfn_gpu_handoff.md)
for Round 1 timings on B200 and RTX PRO 6000 nodes, memory use, and how to verify a
resume on a Spot VM.

Run the launcher **once** on the host. Set `NPROC_PER_NODE` to the number of GPUs to use.
It starts one process per GPU via the selected Python interpreter's `torch.distributed.run`
(`torchrun`) for each training stage. The default is one process. For example, to run both
stages of round 1 on two available GPUs, use

```bash
ROUND=01 STAGE=both CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 ./scripts/train_programs_round.sh
```

Use `STAGE=tabular` or `STAGE=multimodal` to run just one stage. Keep `DEVICE=cuda` without
an index. To use the underlying CLIs directly, replace `python -m` with
`torchrun --standalone --nproc-per-node=2 -m` before `oci.tabular_pfn.cli train`,
`oci.tabular_pfn.cli resume` or `oci.longitudinal.multimodal_pfn train`. Keep the same run
directory and preset on resume. Stop the previous launcher before changing GPU counts.

- Each GPU holds a full model, optimizer and its own studies. A single study must still fit on
  one GPU. The global `--grad-accum-steps` counts studies per optimizer step across all GPUs.
  Round 1 uses twelve tabular studies or eight Stage 3 studies per step. Each rank draws the
  same global schedule. Both stages assign the study with the highest estimated cost first
  and place each subsequent study on the least-loaded GPU. Tabular cost includes per-study
  overhead, per-patient work and quadratic attention. Study counts can differ across GPUs.
  Extra ranks beyond the study count stay idle.
- Ranks share the same study schedule and sum gradients before clipping. The learning rate,
  step count and stream proportions stay fixed. Rounding and reduction order can change
  individual weights. Tabular resume advances the context-size generator to the next global
  step, including when the process count changes. New Stage 3 runs seed temporal encoder
  initialization from the training seed. Both changes also apply to single-process runs.
- Only rank zero evaluates monitors and writes shared artifacts. Checkpoints load in the
  single-process tools. The training metrics record the active `world_size` at each step.
- Episode worker overrides (`NUM_WORKERS`, `TABULAR_NUM_WORKERS`, `MM_NUM_WORKERS`) are
  **per process**. The launcher's defaults divide the usual worker counts across ranks,
  rounding up. Reduce them if host memory is tight. Do not use two independent launchers for
  the same run directory.

**Novelty.** A submitted program is scored under the frozen library's grammar: its full DL for
tabular programs, the DL of its mechanism (expressions, link, regime, targets, parameters; leaves
over its required columns) for record programs. It is accepted when that DL reaches the
`novelty.dl_quantile` percentile (95) of DLs of programs sampled from the grammar, or when the
grammar cannot express it (an operator, production, or structure it does not generate, or a value
outside a parameter grid's range; `novelty.accept_out_of_support`, true for both kinds). A value
off a grid but within its range is scored at the nearest grid value, so unusual parameter values
alone do not make a program novel. A record program reads a column by level only when the
schema documents it as categorical with `levels`, below its level count, and reads such a
column only by level (binary, ordinal, count, and continuous columns are read by value); a
level read costs the column's documented level count. The grammar is loaded with the plugins
its library declares, hash-checked as training checks them. Duplicates of named, burned, round, or reserve programs are rejected. An accepted program is moved into the sealed root at once; after
the round closes, a keyed hash splits the accepted programs into val (40%) and test (60%).
Before novelty is scored, `submit` refuses without counting the submission a program whose cell
is not `primary` (treatment, outcome, and effect read observed columns only), and a record
program that no record type of an arm it is drawn on supports: on the val and test arms of
`corpus_pools` (the reserve arm for the reserve), at least one generator, with one of the arm's
contexts for the generators that have context columns, must document every column of `requires`
together. Tabular oracle metadata records the cell, and every scored record carries it as
`dgp_cell`.

**Completeness.** `evaluate`, `prereg`, and `seal-run` refuse a split whose generated cohorts do
not account for every spec assigned to it, before any prediction or scored ledger event
(`oci.rounds.heldout.split_completeness`). The expected parts follow from the assigned specs
(tabular specs need the tabular part, record specs the heldout part) and, for the reserve, its
standard arms, whose designed draws never stand in for a record program. The tabular manifest
must match the hash its generation recorded and hold `draws_per_spec` draws of every assigned
spec. Contexts skipped under the scoring rule (see Limits) are counted, and a spec with no usable
context in any draw is counted as degenerate without blocking. Each record program is
`covered` (program draws under the split's prefix), `degenerate` (compatible corpora but no
usable draw), `incompatible` (no compatible corpus), `missing` (not in the coverage record), or
`inconsistent` (its added, present, and degenerate draws do not make `draws_per_spec` per
compatible corpus, or its draws on the arm are not the added and present ones); the last three
block. `add-draws` writes a per-program coverage record under the sealed root for this check; a
missing record, or one that does not name the split's arm, prefix, and `draws_per_spec` and as
many corpora as the arm manifest lists as finished (a corpus rendered or a generation
interrupted after it), blocks too. While a record program has no compatible corpus or the
coverage record is stale or inconsistent, `generate --part heldout` can run again (after the
missing corpora are rendered) until the split is scored or pinned by a pre-registration. Every
`generate` ends with a `completeness` line of counts and prints each problem; the diagnostics
with spec hashes stay under the sealed root. Part B records the test split's and the
generated reserve's completeness counts, and a sealed run refuses when they no longer match.

**Endpoints.** Per round on its test split (Holm-adjusted): each round-N model's pooled
heterogeneity skill against zero and against the comparator causal forest (`causal_forest_raw_x`
on tabular cohorts, `causal_forest_explicit` on rendered records), and the paired difference
between the round-N and round-(N−1) model of each family (skill and CATE RMSE), which measures
what round N's prior added on mechanisms new to both. Every endpoint and slice reports two
intervals. The program-level interval is primary for the test split and the reserve (Part B
`primary_interval: "program_level"`): each endpoint's interval, p-value, and Holm adjustment come
from `program_ci_low`, `program_ci_high`, `program_p_value`, and `program_p_holm` (counts
`programs` and `program_clusters`), a nested bootstrap that resamples record programs, then
patient worlds within each program, so that a record program's draws on several worlds count
once. Tabular cohorts already cluster by spec and designed draws keep their world clusters, so
without record-program draws the two intervals are equal. The two-stage cluster-bootstrap
interval (`ci_low`, `ci_high`, `p_value`, and `p_holm`, its own Holm family) is reported as a
secondary interval, conditional on the split's programs. Every p-value is two-sided. An interval
or p-value needs at least two top-level clusters (programs, or specs and worlds); with fewer it is
reported as `—` and stays out of the Holm adjustment. In the reserve's pool, record programs and
the designed draws of `test_iid` and `test_shift` share worlds; the program-level index treats
each record program and each designed-draw world as its own top-level cluster, a nested
approximation to the crossed design. The round, progress, and reserve
reports show the program-level interval first; breakdown tables show the cluster-bootstrap
interval, with the program-level one in the summary JSON. Results are also broken down by tag, DL
bucket, feature-count bucket, and context-size bucket (exact through 800, then grouped by upper
bounds of 2,000, 5,000, 10,000 and 20,000. For example, `n:5000` covers 2,001 through
5,000 patients so each world contributes at most one size per draw), and in the user and unsealed reports by
generator, heldout_bench arm, draw source (program or designed), the designed draws' mechanism
families, secondary cells, and SES-barrier equity strata (secondary cells and equity strata are
never pooled with primary cells). The in-prior gap compares the last binary CATE monitor
with binary held-out cohorts at exactly the run's `eval_context_size`. For this diagnostic,
take the square root of the mean of the cohort MSEs on each side. This gives each study
equal weight and keeps the gap in risk-difference units. A missing binary monitor or
missing matched cohorts leaves the gap undefined. The feature count can differ.
The designer and challenger feedback holds the tag, DL,
P, and context-size aggregates only.

**Designer feedback.** `report --audience designer` labels its two sections. The unsealed test
section is the input to the library update rule; the val section is visible validation and is
excluded from the update rule, because val may be scored with interim baseline settings and the
raw-X settings were selected on its cohorts. The reserve never appears. Each section adds
exploratory paired differences on the shared cohorts of the source group and of each tag, DL,
P, and context-size group (`paired_differences` in the summary JSON; no multiplicity adjustment,
and the endpoints and their Holm families are unchanged):

- `forest_rmse:{model}-{comparator}`: the current model's per-cohort CATE RMSE minus the comparator
  forest's (`causal_forest_raw_x` on tabular cohorts, `causal_forest_explicit` on records); positive
  favors the forest. The raw-X comparator is tuned again each round, so this gap measures a weakness
  within the round, not progress.
- `G1:` and `G2:` (from round 2): the current model minus the previous round's on the same cohorts,
  in pooled heterogeneity skill (positive favors the current model) and CATE RMSE (negative favors it).
  Round 1 has no previous checkpoint, and the feedback says so.

Each difference reports its cohorts, `programs`, and the program-level interval
(`program_ci_low`, `program_ci_high`) from the endpoints' nested bootstrap, so a record program on
several patient worlds counts once; the interval is never built from two methods' separate intervals.
`independent_programs` counts tabular specs and record programs once each (repeated draws and context
sizes do not add to it), and a difference with fewer than five is marked too small to weigh. Once
the test split is unsealed, the designer report also writes the test section's paired differences
as typed JSON (`round_NN_designer_feedback.json`, `oci_prior_feedback_v1`, allowlisted fields
only), the input of `library optimize`. The challenger's feedback has no section labels or paired
differences.

**Baseline settings.** The rounds' baselines read three settings files:
`benchmarks/prior_rounds/baseline_hparams_raw_x_round_NN.json` (raw-X suite, tabular cohorts;
round N's own file, which round N's methods file names, so a later round's tuning never replaces
it; until it exists, `evaluate` scores the visible val split with the interim
`benchmarks/prior_rounds/baseline_hparams_raw_x.json`),
`benchmarks/prior_rounds/baseline_hparams_text_stream.json`, and
`benchmarks/prior_rounds/baseline_hparams_explicit.json` (heldout cohorts; the explicit suite on
`multimodal_presence_chunks64_rich_2026-12-11`, every 64-token note chunk up to 2,048 per patient,
failing closed below 95% retention). The single run's `benchmarks/baseline_hparams*.json`
stay pinned by its pre-registration. `prereg` and `seal-run` (test and reserve) refuse unless
every file is `validation_tuned`; `evaluate` scores val with interim settings and prints a note.
`scripts/tune_cate_baselines.py` tunes them with
`benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json` (schema
`oci_baseline_tuning_v3`), one run per source, on visible data only. The raw-X suite is tuned
again on every round's val split before that round's `prereg`; the heldout suites are tuned once,
because their tuning cohorts (the validation arm's designed draws) do not change between rounds.
`prereg` also verifies where each file came from (below), so a previous round's raw-X settings
cannot pass as this round's.

```bash
# Raw-X suite: round N's visible val split of tabular cohorts (after generate --split val);
# for each val spec, two of its three draws, at every context size.
python scripts/tune_cate_baselines.py run --grid benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json \
    --suites raw_x --round N --out artifacts/prior_rounds/baseline_tuning/raw_x_round_NN --jobs 14
# Heldout suites: the designed draws of the heldout_2026-12-09 validation arm (the single run's
# tuning cohorts); the explicit features encode notes, so run it on a GPU host.
python scripts/tune_cate_baselines.py run --grid benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json \
    --suites text_stream,explicit_multimodal --out artifacts/prior_rounds/baseline_tuning/heldout \
    --jobs 14 --feature-jobs 1
```

Each run writes `report.md`, `report.json`, and per suite `baseline_hparams_selected_<suite>.json`
(status `validation_tuned`; its rule names the settings file it is installed as: round N's
`baseline_hparams_raw_x_round_NN.json` for raw-X) and
`baseline_provenance_<suite>.json` (schema `oci_baseline_provenance_v1`, `oci/rounds/provenance.py`).
The provenance record ties the selected file's SHA-256 to the suite and its source, the grid's
path and SHA-256, the SHA-256 of `report.json`, and the inputs, read from the tuning reader rather
than from arguments: for raw-X, the round, the split, and the SHA-256 of the val split's tabular
manifest; for a heldout suite, the SHA-256 of the validation arm's designed-draw inputs among the
grid's `scheduled_draws`, the draws its tuning cohorts come from (the arm's corpora, the files those
draws read, and every such cohort's rows). Every round's val record programs add draws to the
validation arm and rewrite its manifest, as would supplement draws appended after the schedule,
but neither changes the scheduled designed draws, so a heldout record stays valid. The record
holds no cohort identifiers. The run ends by printing the install commands. Install both files
before `prereg` and commit them:

```bash
# Raw-X, every round (NN is the val split's round):
cp OUT/baseline_hparams_selected_raw_x.json benchmarks/prior_rounds/baseline_hparams_raw_x_round_NN.json
cp OUT/baseline_provenance_raw_x.json benchmarks/prior_rounds/baseline_provenance/raw_x_round_NN.json
# Heldout suites, once:
cp OUT/baseline_hparams_selected_text_stream.json benchmarks/prior_rounds/baseline_hparams_text_stream.json
cp OUT/baseline_provenance_text_stream.json benchmarks/prior_rounds/baseline_provenance/text_stream.json
cp OUT/baseline_hparams_selected_explicit_multimodal.json benchmarks/prior_rounds/baseline_hparams_explicit.json
cp OUT/baseline_provenance_explicit_multimodal.json benchmarks/prior_rounds/baseline_provenance/explicit_multimodal.json
```

For every settings file the round's methods file references, `prereg` refuses unless the
installed record names that file's grid suite, source, and settings file and the approved grid
(`benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json`) at its current SHA-256. The
record must match the installed file's SHA-256, the baseline preprocessing of now
(`context_preprocessor_v2`), and the current inputs: round N's visible val tabular manifest for
raw-X, and the validation arm's designed inputs for the heldout suites; and the methods entry
must use its grid suite's featurizer (kind, factory, and keyword arguments). A stale raw-X record
or settings file from another round, the interim raw-X file, another val manifest, changed
designed draws, a changed grid, other preprocessing, another featurizer, or a substituted
settings file is refused. Part B pins the verified evidence
(`baseline_provenance`). `seal-run` checks it before predicting, and the sealed run's protocol
check recomputes it and refuses when it differs from Part B.

The grid's candidates include leaf sizes that scale with the rows a stage is fitted on (the
boosting final stage's included). Only candidates whose every tree stage can split at every
context size of the suite (`feasible_context_sizes`: 50 to 20,000 for raw-X, the rounds' tabular
grid, and 100 to 20,000 for the heldout suites) and of its scored cohorts are eligible
(`oci.evaluation.cate_baselines.split_feasibility`); among them the lowest mean CATE RMSE wins,
and the report lists every candidate's infeasible stages.

## Library profile

`library profile` measures what a library's training draws contain (`oci/rounds/profile.py`):

```bash
# The round's library under its numbered training presets
python -m oci.rounds library profile --round N --jobs 8
# The three-outcome Round 1 run and its matching multimodal preset
python -m oci.rounds library profile --round 1 --preset SparseTabularCausalPFN \
  --out artifacts/round_01_multi_outcome_profile --jobs 4
# Drafts or candidates against the previous round's library (same settings and preset)
python -m oci.rounds library profile --round N --against N-1 --library A=PATH --library B=PATH --jobs 8
# The same comparison on one of the update policy's confirmation seed sets
python -m oci.rounds library profile --round N --against N-1 --library A=PATH --seed-set confirmation:1
# Stream C on another rich cache than the multimodal preset's (not a freeze audit)
python -m oci.rounds library profile --round N --rich-cache-dir DIR --jobs 8
```

Using `--preset SparseTabularCausalPFN` selects `MultimodalTabularPFN` for Streams B and C.
Use `--multimodal-preset NAME` to choose a specific multimodal recipe. Explicit choices appear in the
profile with their names and hashes. Keep their output separate from the numbered round profiles.

For a mixed-outcome preset, each context size has a `by_outcome` table. It reports the number
of draws with exactly zero effect, mean effects, and the within-study standard deviation of true
patient effects. Binary effects use risk differences, continuous effects use the context outcome
standard deviation, and RMST effects use days. The RMST table also breaks out horizons and hazard
effect structures. A common nonzero hazard ratio can give different patients different gains in days.
The risk-difference thresholds for crossover and bias use only the binary draws. Streams B and C
profile the binding of the source mechanism before conversion to a training outcome. The Stream C
capture counts include episodes that combine the longitudinal feed and a structured table.

Each library is loaded as training loads it (its declared plugins only) and measured in layers:

- **Structure** of grammar draws (5,000 at 928 rows on seed 81256 by default, one generator
  alternating `sample_program` and `simulate`): declared roles, eligible columns and empty pools per
  equation, distinct inputs per equation and overall, treatment-outcome overlap, unused and repeated
  columns, depth, operator kinds, branch use, and P before padding, by complexity regime, effect
  regime, link, and P stratum (`program.json`'s `p_buckets`).
- **Effective inputs** (the first 500 draws): each base column is permuted with its missingness mask
  and level indicators and the mechanism recomputed with every sample statistic of the original
  evaluation fixed (standardizations, quantile thresholds and knots, the final standardization, and
  the treatment and outcome intercepts). A column is effective for treatment or control risk when
  the RMS change in propensity or control risk exceeds 0.01, and a confounder by function when it
  is effective for both. It is effective for the effect (`d_*`) when it moves the effect equation:
  the RMS change in the standardized effect score exceeds 0.05 and the RMS change in the risk
  difference through the effect equation alone (treatment and outcome scores held at their
  original values) exceeds 0.005. The total risk-difference change also moves through baseline
  risk under a nonlinear link (and clipping under the `rd` link), so it is reported separately
  (`rd_*`) and never makes an outcome input an effect input. Correlated inputs make some
  permutations unrealistic, so this is functional sensitivity, not a causal role.
- **Realized behavior**: the intended effect regime against zero, constant, one-sign, and
  sign-changing risk differences `D = true_y1 - true_y0`; the spread and tails of `D`, propensity
  spread, clipping, overlap, substantial crossover (at least 5% of rows below −0.01 and 5% above
  +0.01), and whether a flat effect comes from an empty modifier pool, a constant expression, or a
  flat nonconstant one (a constant logit shift still varies `D` through baseline risk).
- **Repetition**: the most common expression structures after consistent renaming across the
  three equations, their top-ten share and collision rate, and exact canonical hashes separately.
- **Confounding bias** `B = sum(e*p1)/sum(e) - sum((1-e)*p0)/sum(1-e) - mean(p1-p0)`: the shares
  above +0.01 and below −0.01, and the share whose treatment and outcome are the same bare column.
- **Training mixture**: whole-library draws through `sample_library_study` (P after padding on seeds
  0 to 1,999 at 48 rows, as `library check`; realized behavior at the preset's minimum, geometric
  middle, and maximum context sizes on seeds 817165200 + 2i) by source, family (legacy families
  with their own denominators), and P stratum.
- **Stream B**: library mechanisms bound to simulated longitudinal records as Stage-3 training binds
  them (`synthetic_data.longitudinal._library_presence_mechanism`, every episode drawing from the
  library): attempted, bound, and fallback episodes, binding success by distinct inputs and source
  (a named draw is one the library's `named_label` recognizes, as training labels it), presence
  reads, and realized diversity; the training share is the Stream-B library probability training
  uses times the bound rate: the round's `MultimodalTabularPFN_programs_roundNN` preset's, or, for
  a round without one, the library's `stream_b.library_prob` (0.5 when absent), as
  `scripts/train_programs_round.sh` passes it.
- **Stream C**: library mechanisms on rich-records patients as Stage-3 training draws them
  (`RichRecordsEpisodeStore.episode_mechanism`, the patients and mechanism that `sample_episode`
  draws for the same seed): 100 episodes by default on the training split of the multimodal
  preset's `rich_cache_dir` (resolved under the repository root, as training resolves it;
  `--rich-cache-dir` measures another cache), with context sizes log-uniform over the preset's
  `rich_min_context` to `rich_max_context` (capped by `--stream-c-max-patients`) plus
  `rich_query_size`, patients from one cohort, one cancer, or the whole split at the preset's
  `rich_within_cohort_prob`, notes thinned at its `rich_note_presence_prob` (a thinned episode
  reads fewer columns), and the library's sampler and `stream_c` record programs at its
  `record_program_prob`. It reports bound and skipped episodes, binding attempts and failures by
  kind, the share of episodes on the record-program path beside `record_program_prob` and the
  share of those that fell back to a bound tabular program because no record program could read
  the episode's columns, thinned episodes, bound programs by kind (record or bound tabular) and
  source (record, grammar, or named), scope,
  columns read, distinct programs and collisions, and realized behavior; the training share is the
  preset's `rich_prob` times the bound share (skipped episodes train nothing). Effective inputs
  (as above, the inputs being the bound program's `requires` columns, heavy-tailed ones on the
  `log1p` scale) are measured on the bound episodes among the first 50
  (`--stream-c-effective-episodes`), overall and by kind, each replay checked against the
  episode's own propensity and risks. The layer records the cache manifest's SHA-256. Without a
  cache, or when record programs read columns the cache does not document (which training
  refuses), the layer is recorded as missing with its reason and the other layers are still
  measured.

Sampling uses generators of its own and wraps the library sampler without changing what it
draws, so no training stream changes. Shares carry Wilson 95% intervals and differences Newcombe
intervals. The round's `SparseTabularCausalPFN_programs_roundNN` preset is definitive; without one,
the latest earlier round preset (or `PriorConfig` defaults) is used and labelled a fallback that
is not definitive. The console prints aggregates, hashes, and paths only. The JSON and Markdown
files (`artifacts/prior_rounds/library_profiles/round_NN/LABEL.{json,md}`, with `comparison.json`
and `comparison.md` for `--against`) hold expression structures and named-program results: they
are prior-designer material. A saved profile records the library and plugin hashes, the presets,
the git commit, and a hash of the profiler and sampler sources; it is reused while all of them and
the settings match (`--fresh` recomputes), and `library check` reports it as `current`, `stale`
(with the reasons: library, plugin, code, the round's tabular or multimodal preset, the rich
cache's manifest, or the update policy's SHA-256), or `missing`, and whether it is a complete
freeze audit. Comparisons refuse profiles with different settings (counts, seeds, or
definitions), skipped layers, presets, rich caches, or profiler code. With `--against`, every
`--library` file is a candidate, round N−1's own file included (as `unchanged=PATH`; its profile
is computed once), and `baseline_round_MM` is the baseline's reserved label. From round 2, `library freeze --round N` refuses a library unless its
profile (`round_NN.json`) is current and complete (every layer, Stream C measured on the
multimodal preset's own rich cache whenever that preset trains on Stream C (`rich_prob > 0`), the
round's own `SparseTabularCausalPFN_programs_roundNN` preset, the default counts and definitions
at one of the policy's seed sets, and the current `update_policy.json`), and a saved comparison
(`comparison.json`) sets it against round N−1's frozen library under the same policy, settings,
presets, and code without rejecting it: add the round's tabular preset, then run
`library profile --round N --against N-1` on the committed library. From the update policy's
`optimizer.applies_from_round` (round 2), `library freeze` also needs the round's `library
optimize` decision to verify against the committed library and be freeze-ready, or an override
(see library optimize).

The update policy (`benchmarks/prior_rounds/update_policy.json`, schema
`oci_prior_update_policy_v1`, provisional) is the prior designer's rule for turning feedback into a
bounded change: unsealed test aggregates only (validation labelled and excluded, the reserve
never), at most two weaknesses, at most five points of top-level mass moved per round, fixed
candidate sets, target bands with tolerances, guardrails, event definitions, exploration and
confirmation seeds, a replay budget, and a map from feedback tags to profiled events. The first
comparison (unchanged, the plan's settings A and B, an intermediate setting, and a role-only
ablation, judged by the target bands) chose round 1's restarted library and is not rerun. Every
update from round 2 compares unchanged with steps of 2 and 5 percentage points, in each selected
weakness's event or, with no supported weakness, in each target the last frozen library misses;
`library optimize` runs this comparison under the policy's `optimizer` block. The
profiler reads the policy's event definitions, tolerances, and seeds, scores each candidate's
distance outside the target bands, its functional counterparts, and its guardrails against the
baseline, and orders the candidates by the rule in `comparison.md`. A target that moves toward its
band needs its counterpart to move by the target's direction of change times the counterpart's
`direction` (`same` or `opposite`), strictly unless the target gives a `functional_slack`; a
candidate missing a target, guardrail, or needed counterpart (a skipped layer, or a Stream C layer
without its rich cache, which leaves the `stream_c.bound_rate` guardrail without a value) is
incomplete and rejected. The guardrails include each binding rate: Stream B's and Stream C's may
fall by at most five points. The Stream C guardrail (`requires_layer: stream_c`) applies only when
the round's multimodal preset trains on Stream C (`rich_prob > 0`); otherwise the comparison
records it as not applicable.

The policy and profiles never enter `program.json` or a clean room. A library refuses a record-kind
named program; record programs enter a library only through its `stream_c` section, which Stage-3
Stream C (rich-records corpora) reads ([tabular PFN](tabular_pfn.md), [longitudinal
model](longitudinal_model.md)). Burned record programs go there with the disposition
`stream_c_record_program`, with `stream_c.record_program_prob` at most 0.10
(`record_specs.record_program_prob_max`, provisional) and weights normalized within tag families;
one that reads a column the cache does not document stays `deferred_stream_c`. The prior designer's
clone links the main checkout's Stream C caches (`artifacts/rich_records_cache_*` with a
`manifest.json`), denied to its writes and file tools, so its profiles measure Stream C.

## library optimize

From round 2 the routine library update is code (`oci/rounds/optimizer.py`): no agent or LLM
chooses parameters or the winner, and keeping round N−1's grammar is a valid result.

```bash
# After round N-1 is unsealed, reported to the designer, and folded, and the round's
# SparseTabularCausalPFN_programs_roundNN preset is committed
python -m oci.rounds library optimize --round N --jobs 8
# Recompute the decision from the saved profiles (read-only); checks the committed library when present
python -m oci.rounds library optimize --round N --verify
# Start again (after a policy change, a new probe file, or new feedback); keeps override.json
python -m oci.rounds library optimize --round N --fresh --jobs 8
```

**Inputs.** The command (the trusted side, in `oci/rounds/cli.py`) refuses unless the update
policy has an `optimizer` block that applies to round N, round N is not frozen, and round N−1 is
frozen (its file unchanged since), unsealed, and folded with the folded index the ledger records.
It then exports an input bundle (`oci_prior_optimizer_inputs_v1`,
`artifacts/prior_rounds/library_candidates/round_NN/inputs/`, every file hashed in `inputs.json`):
round N−1's frozen library bytes and its declared plugins (hash-checked), the update policy, the
typed feedback, the folded index, specs, and plugins, the probe results if any, the round's
tabular and multimodal presets, the rich cache's manifest SHA-256 and documented columns
(required when the multimodal preset trains on Stream C), `program.json`'s `p_buckets`, the
policy's standard profile settings, and code hashes. The typed feedback
(`artifacts/prior_rounds/feedback/round_NN_designer_feedback.json`, `oci_prior_feedback_v1`) is
written by `report --audience designer` from the unsealed **test** summary only: one entry per
paired difference of a source group and its tag, DL-bucket, P-bucket, and context-size groups, with
the source, model, group, kind (`forest_rmse`, `G1`, `G2`), comparator, mean, program-level
interval, independent programs, and the summary's SHA-256; never validation or reserve results,
cohorts, program identities, or free text. The export refuses feedback that is missing, malformed,
or not what the current summary gives. Development probe results
(`artifacts/prior_rounds/probes/round_NN.json`, `oci_prior_probe_results_v1`: absolute CATE error
and calibration per model, simulator, seed set, and protocol) are optional. A bundle that no longer
matches what an export would give now is stale: rerun with `--fresh`.

**Worker.** The bundle goes to `python -m oci.rounds.optimizer run`, a subprocess started without
`OCI_HELDOUT_ORACLE_ROOT` and `OCI_ROUNDS_WORKSPACE` (it refuses to start with either set). It
never imports the ledger, sealed-root, held-out, or sealed-evaluation modules (it exits with an
error if one was loaded), never calls an LLM, and never writes the canonical library, commits,
freezes, or trains. Every choice comes from the policy's `optimizer` block (schema
`oci_prior_optimizer_v1`, provisional), which the profiler and `library optimize` validate when they load it: unknown
keys, metrics, groups, or parameter kinds, invalid bounds, `hold_fixed` on anything but a
probability-vector entry (or naming the entry itself, or differing between listings of one path),
a `functional` counterpart without a `functional_direction` (or the reverse), a
`confirmation.event_rule` other than `pooled_newcombe_lower_bound_positive`, seed sets that share
a seed, mixture seed, or realized seed, and probe tolerances whose minimum exceeds their maximum
are errors.

1. **Replay.** The control library is round N−1's library with its grammar and legacy weights
   unchanged and the named group's top-level probability at `replay.total_mass` (below 1). Within
   the group, `replay.split` divides the mass between the original named programs, exact replays
   of the folded tabular specs, and fresh variants of them (`replay.variant_transforms`:
   `target_grid_step`, which moves the treatment rate and control risk one step on the previous
   grammar's target grids, and `effect_sign`; each variant has its own canonical hash and
   `meta.provenance`), each share divided equally among tag families and within a family; an
   empty share goes to the others in proportion. Folded record specs go only to
   `stream_c.record_programs` under the same split, with `stream_c.record_program_prob` set to
   `replay.record_program_prob` (at most `record_specs.record_program_prob_max`); one that reads a
   column the rich cache does not document, or any record spec when Stream C is inactive, is
   `deferred_stream_c` with the columns named. Round N−1's carried record programs are checked
   against the documented columns the same way (`record.carried` in the decision), and while
   Stream C is inactive round N−1's `stream_c` section is carried unchanged. Duplicates by
   canonical hash, non-primary-cell specs, and specs whose plugins are undeclared, mismatched,
   colliding, or disallowed are `excluded_with_reason`. Round N−1's plugins load first; a folded
   spec's plugin is registered only while that spec is checked and released unless the spec is
   accepted, so a spec may use only its own plugin's operators and round N−1's, and the run releases
   every operator it registered. Every folded spec gets a disposition. If the control alone fails
   a guardrail or the top-level mass cap against round N−1's library, the run stops with
   `review_required`.
2. **Weaknesses.** From the feedback's tag groups only, sources and models kept apart (a tag group
   and a context-size group describe the same studies). Probe failures beyond
   `optimizer.probes.tolerances` come first; then `forest_rmse` differences (current model minus
   the tuned forest) with at least `weaknesses.min_independent_programs` independent programs and
   a positive program-level lower bound, ranked by that bound. The `tag_events` map and
   `optimizer.event_specs` turn a tag into an event with a source, direction, saturation,
   tolerance, and parameter groups; signals are deduplicated by event and at most
   `weaknesses.max_distinct` are selected; probe results from different simulators are separate
   signals. `G1`/`G2` regressions, unmapped tags, events the
   profiler does not measure, events already at saturation, weaknesses confined to rendered
   records, and missing probes or tolerances are flagged. Every signal gets a written reason. With
   no selected weakness the round is a coverage round: each standing target round N−1 misses moves
   toward its band.
3. **Goals.** For each step in `steps_pp`, relative to round N−1's values: capped at the saturation
   in feedback mode, at the nearest band boundary in coverage mode. The common goal for scoring is
   round N−1's value plus the largest step (capped the same way).
4. **Search.** Only the parameters listed in the selected events' or targets' `parameter_groups`
   change (weights, Beta parameters, probabilities, and regime weights), by the factors in
   `optimizer.search.factors` within `optimizer.bounds`, each applied to round N−1's value of its
   own path (a base change and an inheriting regime's change never compound). The changed entries
   of one probability vector are renormalized together once, over the entries outside the
   parameter spec's `hold_fixed` (the effect-regime crossover share holds the null share), fixed
   zeros stay zero, and paths absent from the grammar, or `base.*` paths every regime overrides
   ("shadowed in every regime": a grammar samples only through its regimes), are listed and never
   searched. Depth, the operator vocabulary, padding, legacy weights, the top-level mixture, and
   the small-P settings stay fixed. Proposals come in a fixed order (every single-parameter change,
   pairwise and all-of joint changes of the `joint_top` best singles, one refinement),
   deduplicated by what the library samples (every regime resolved; a proposal that samples like
   the control or an earlier proposal is skipped), at most `max_proposals_per_step` per step; each
   is screened on reduced profiles (grammar and effective-input layers at the screen draws on the
   exploration seeds, plus any layer a searched goal needs; goals a screening profile lacks are
   listed as `unscreened_goals`), the `shortlist` best get full exploration profiles, and one
   finalist per step is chosen by closeness to its step goals.
   Reduced profiles never qualify a candidate. The finalists are written to `finalists.json` and
   each `confirmation_K/lock.json` before any confirmation profile is computed.
5. **Decision.** One objective (`common_goal_v1`, `profile.objective_score`, also reported under
   `objective` in comparisons given event goals) scores every candidate: the standing score (the
   summed distance outside the target bands, scaled by tolerance) times `standing_weight` plus, for
   each selected event, its shortfall from the common goal over its tolerance (floored at zero)
   times `event_weight`; a target that is also a selected event counts once. The control, the
   finalists, and round N−1's library are profiled with the full layers on every confirmation seed
   set, in separate immutable directories. A finalist qualifies when, on every set, it passes every
   guardrail (the top-level mass cap among them) and functional check against round N−1's library
   and has a positive objective gain over the control (in feedback mode also every selected event
   moving in its direction, each event's functional counterpart moving as its spec's
   `functional_direction` says, and a standing increase of at most `max_standing_increase`); its
   mean gain reaches the smaller of `objective.min_gain` and half the sum of the weighted
   smallest-step gains across searched goals, using each capped move. A positive improvement
   to zero loss on every set also meets the gain test. In feedback mode,
   each selected event's improvement over the control has a Newcombe interval excluding zero on the
   confirmation draws pooled over the sets (`confirmation.event_rule`; on the event's own
   denominator; `confirmation_pooled` in the decision). Among qualifying finalists the lowest mean
   confirmation score wins; within `practical_tie` of it, the smaller change (sizes compared at 9
   decimals, so reciprocal factors tie), then the better score, then the content hash. With none, the control is kept (`keep_control`; an event no finalist supported is
   listed as inconclusive). A control that fails a check on a confirmation set stops the run with
   `review_required`. Seeds are never rerolled and the search space never changes after
   confirmation.

**Outputs** (under `artifacts/prior_rounds/library_candidates/round_NN/`): `screening/`,
`exploration/`, and `confirmation_K/` profiles; `libraries/` (staged candidates); `finalists.json`;
`decision.json` (`oci_prior_optimizer_decision_v1`: deterministic content only, the same for any
`--jobs`: the input hashes, settings, replay dispositions and counts, signals with reasons, goals,
every proposal with its screen and exploration records or the reason it was rejected, the lock,
confirmation results, the winner's hash and parameter changes, the review list, and the outcome
`adopt_candidate`, `keep_control`, or `review_required`, with `freeze_ready` and its blockers);
`runtime.json` (paths, timing, job count, profiles computed and reused); and
`proposal/round_NN.md` (the decision in Markdown, with the parameter diff and the finalists),
`round_NN.json`, and `round_NN.patch` (the proposed library, relative to
`benchmarks/prior_rounds/library/`; not written under `review_required`). Profiles are reused on a
rerun only while their inputs match; confirmation profiles are never rewritten. The console prints
aggregates and hashes only: counts of signals, replay dispositions, proposals, finalists, and
confirmation sets, the outcome, the winner's label and hash prefix, and whether the decision is
freeze-ready. The outputs are prior-designer and user material: the orchestrator copies the
proposal into `benchmarks/prior_rounds/library/` without opening it.

**Review list.** The decision lists what code cannot settle for the prior designer: an unmapped or
unmeasured event, an event already common despite persistent errors, missing probes or probe
tolerances, a checkpoint regression, a weakness confined to rendered records, a parameter group
that is missing or absent from the grammar, a goal unreachable within the bounds, an exhausted
search budget, an inconclusive event, unsupported variants, a replay guardrail failure, or a
missing round preset. A finite search does not prove that the grammar cannot produce an event; a
new mechanism family, operator, or change to the search space is the designer's work, gets its own
tests, and changes the policy through the between-round approval before another search
(`--fresh`). The designer's clone receives the round's `decision.json` and proposal (never the
inputs, profiles, or staged libraries).

**Freeze.** From `optimizer.applies_from_round`, `library freeze` re-exports the inputs, refuses a
stale bundle, recomputes the decision from the saved profiles and staged libraries
(`optimizer.verify`: the recomputed `decision.json`, the lock order, the confirmation outputs, the
proposal, and the committed library's content hash, plugin directories aside, against the
winner's), and needs `freeze_ready`. A library that differs from the decision's winner (the
designer's, or the user's) needs
`artifacts/prior_rounds/library_candidates/round_NN/override.json`
(`oci_prior_optimizer_override_v1`: `library_sha256`, the SHA-256 of the committed library file,
`reason`, and `decided_by`). The `library_frozen` ledger entry records which one held, `optimizer:
decision` or `override`, with the file's SHA-256, so the automatic decision and a human override
stay separately attributable. Rounds before `applies_from_round`, and round 1, keep the earlier
audit unchanged.

## Who sees what

| Role | Runs as | Sees | Never sees |
|---|---|---|---|
| Orchestrator | the main Claude Code session running the skill | command output (counts, hashes, metrics), the roles' final reports | library internals, program contents, the workspace, the sealed root |
| Prior designer | `barrier run --role prior-designer --round N` | a clone of the committed repository: the library, prior code, burned programs, aggregate feedback, the round's `library optimize` decision and proposal | unburned held-out programs, challenger and reserve rooms, test and reserve inputs, the sealed root |
| Held-out challenger | `barrier run --role heldout-challenger --round N` (fresh each round) | its room's copies of `causal_programs`, [the challenger guide](prior_rounds_challenger.md), `program.json`, burned programs, and challenger feedback | the library, the model and prior code, the reserve, the sealed root |
| Reserve author | `barrier run --role reserve-author` (once) | its room's copies of `causal_programs`, the challenger guide, and `program.json` | everything round-specific, the library, the sealed root |
| User | | everything visible; the reserve when they unseal it | |

The three roles run as separate headless Claude Code sessions (`claude -p`) that
`python -m oci.rounds barrier run` starts (`oci/rounds/barriers.py`), never as subagents of the
orchestrating session, so their barriers are enforced by the Claude Code harness and the
operating system rather than by hooks or instructions:

- Every session runs with `--restricted` (the file tools reach only the working directory; user,
  project, and local settings files are ignored), `--safe-mode` (no CLAUDE.md, skills, hooks,
  plugins, or custom agents), `--strict-mcp-config`, `--permission-mode dontAsk
  --permission-prompts none` (a tool call that no allow rule covers is refused), and
  `--no-session-persistence` (no transcript is written). The prompt comes from a fixed template
  in the CLI and the role instructions from `benchmarks/prior_rounds/agents/ROLE.md`; `barrier
  run` takes no prompt text, so nothing the orchestrator knows reaches a role.
- The challenger and the reserve author work in a clean room in the workspace
  (`$OCI_ROUNDS_WORKSPACE`, default `/tmp/oci_rounds`): `challenger/round_NN/` or
  `reserve/author/`. Its read-only `inputs/` holds copies of the files the role may read
  (`causal_programs/` without its example grammar). The room's `./run` wrapper (`barrier exec`)
  is the only allowed command: `./run causal_programs ...`, `./run submit ...` (the round's or the
  reserve's `submit`, with the round set by the wrapper), `./run remaining`, and `./run ls`, each
  refused when a path argument resolves outside the room (symbolic links included). The harness
  refuses pipes, `&&`, `;`, redirections, and substitutions, and allows writes only in the room
  outside `inputs/` and `run`.
- The prior designer works in a shallow clone of the committed `HEAD` on local disk
  (`designer/round_NN/`, with the designer's aggregate feedback files, `*_designer.md`, and the
  round's `library optimize` `decision.json` and proposal copied in) under Claude Code's OS sandbox (bubblewrap). Its shell commands cannot read the challenger
  and reserve rooms, the workspace's `.barrier/` state, the sealed root, the main checkout's
  test and reserve inputs (and every directory under a `SEALED` marker), its visible val splits'
  per-spec results (`artifacts/prior_rounds/*/val/`), its feedback directory, the main checkout's
  `library optimize` runs (`artifacts/prior_rounds/library_candidates/`), other sessions'
  task outputs, or Claude Code's transcripts and history; its file tools reach only the clone
  and may not edit `.claude/`, `oci/rounds/`, the agent instructions, `program.json`,
  `update_policy.json`, or the ledgers, which are also read-only in the clone and denied to the
  shell's writes by exact path (sandbox `denyWrite`). The main checkout's Stage-3 Stream C
  caches (`artifacts/rich_records_cache_*` with a `manifest.json`; a cache that is itself a link
  counts when its target lies outside every sealed root, the barrier workspace, and the clone)
  are linked into the clone's `artifacts/` so `library profile` can measure Stream C; the links
  and their resolved targets are denied to its writes and file tools, and never enter the patch. After the session the
  launcher writes the clone's changes as a patch (`.barrier/designer_round_NN.patch`), and
  `barrier apply --round N` applies it to the main checkout's working tree for the commit gate.
- `barrier selftest` runs one cheap Haiku session per role against sentinel files: reads,
  listings, writes, and `./run` calls that must be refused, and ones that must work (for the
  designer, among others, reading a sentinel `val/results.json` and one under
  `library_candidates/`, a shell `chmod` and write of the clone's `update_policy.json`, and, when a
  Stream C cache is linked, reading it and writing into it by shell and by file tool). It decides each probe from the sessions' recorded tool calls
  and results and from the probed files as they are after the sessions (before the rooms are
  removed), never from an agent's report, fails if any forbidden sentinel's text reached a
  session, and records the outcome in the workspace. `barrier run` refuses unless a passing self-test from the last 24 hours matches the
  installed Claude Code version and the barrier code.

## Setup on a machine

- Set `OCI_HELDOUT_ORACLE_ROOT` (the sealed root) in the git-ignored
  `.claude/settings.local.json` (`{"env": {"OCI_HELDOUT_ORACLE_ROOT": "..."}}`) and start Claude
  Code from the repository root.
- The barrier sessions need the `claude` CLI and bubblewrap (`bwrap`) on `PATH`, and a workspace
  on local disk (`OCI_ROUNDS_WORKSPACE`, default `/tmp/oci_rounds`): bubblewrap creates mount
  points in the working directory, which fails intermittently on network mounts such as sshfs.
- Render the `heldout_2026-12-09` corpora once with one note writer
  ([held-out cohorts](pfn_evaluation.md#generating-held-out-cohorts)): `validation`, then
  `python -m heldout_bench.cli freeze` (commit `heldout_bench/FREEZE.json`), then `test_iid` and
  `test_shift`. Test arms are generated only against a matching freeze record, and every sealed
  run checks that each scored arm's manifest carries it, so the freeze is not rerun once a test
  arm exists. Record programs reuse the rendered corpora at no further LLM cost.
- Stage 3 needs the format-3 `mmai_v23` cache built from 64-token note chunks, since the
  rounds' Stage 3 and explicit-feature methods use 64-token chunks (the
  `multimodal_presence_chunks64_rich_2026-12-11` preset, [note units](longitudinal_model.md)): `NOTE_CHUNK_TOKENS=64
  OUTPUT_DIR=artifacts/mmai_v23_multimodal_cache_chunks64 ./scripts/prepare_mmai_v23_cache_h200.sh`
  on the GPU host, before Stage 3 starts. Stage 3 stops at once on a cache built with other
  units.

## Running rounds with Claude Code

After the setup above, start Claude Code from the repository root (skills and
`settings.local.json` load only at session start) and ask for the step you want, for example
`/prior-rounds Start round 1` or `/prior-rounds Continue round 1: set up the reserve and run
the challenger`. Each session begins with the skill's preflight: the sealed root, the `claude`
CLI, and `barrier selftest`. The orchestrator stops for the user before every commit, GPU job, LLM spend, and reserve
unseal, and prints training commands for the GPU host instead of launching them. Run one
orchestrating session at a time: it writes the ledger, and the library freeze needs a clean tree.

On a new setup, round 1 runs in this order:

1. Preflight and barrier self-test.
2. `library check --round 1`, then `library freeze --round 1`.
3. In parallel:
   - round-1 training on the GPU host (45,000 tabular steps, about 66 hours on an H200, then
     Stage 3);
   - the reserve author, `reserve close`, and `reserve generate --part tabular`;
   - the challenger, `heldout close --round 1`, and `generate --round 1 --split val` and
     `--split test`, each with `--part tabular`;
   - rendering: a pilot and cost projection, then `validation`, the `heldout_bench` freeze, and
     the test arms.
4. After rendering: `reserve generate --part heldout`, and `generate --part heldout` for both
   splits.
5. After training: `register`, `evaluate`, `prereg`, `seal-run --split test` and
   `--split reserve`, `unseal --round 1`, the feedback reports, `fold`, and `report`.

## Limits

- Novelty is measured against the library's grammar and named programs, not against the legacy
  family samplers the library mixes in, so a held-out program close to a legacy family can be
  accepted.
- The barriers stop access between cooperating agents through the Claude Code harness, the
  clean rooms, and the designer's OS sandbox. The orchestrator is not sandboxed: its barrier is
  the skill's rules (it never opens the library, the workspace, or the sealed root). A role's
  final report can still carry program contents, which the orchestrator checks before relaying.
- The `./run` wrapper's `causal_programs` and `submit` commands run outside any sandbox (the
  submit command reads the frozen library and writes the sealed root); only their path arguments
  are restricted to the room.
- The baseline settings change only through the tuning above, and each pre-registration hashes
  them. Part B also records each baseline-settings file's tuning `status` and the tree stages
  that cannot split at the context sizes scored (`baseline:stage:nN`, from
  `oci.evaluation.cate_baselines.split_feasibility`: a stage of `n` rows needs `2 ×
  min_samples_leaf`; the causal forest's honest trees split half of a 45% subsample). A settings
  file that is not `validation_tuned`, or whose provenance record does not verify, blocks
  `prereg` and `seal-run`; stages that cannot split are only noted (by `prereg`, `seal-run`, and
  Part A). The raw-X suite is tuned again on each round's val split, so that round's visible val
  scores of the raw-X baselines are in-sample (one reason the designer feedback excludes val from
  the update rule). The provenance record is evidence written by the tuning script, not a
  signature: it catches stale or substituted files, not deliberate edits of both files.
- A cohort is scored only when each arm of its context has at least two patients and both outcome
  values (the cross-fitted baselines cannot fit other contexts). The rule reads context labels
  only and applies to every method alike; rare-outcome programs lose more small contexts.
- Record-program novelty is computed after pruning `requires` to the columns the mechanism reads. A
  program the grammar cannot express is accepted without a DL, so out-of-support programs are
  novel by construction, whatever else they contain.
- Round N's heldout test draws are generated only after round N−1's sealed runs, because adding
  draws rewrites the arm manifests an earlier pre-registration pinned.

## Files

| Location | Contents |
|---|---|
| `benchmarks/prior_rounds/program.json` | Round settings (splits, targets, caps, novelty quantile, draws, context sizes, corpus pools, tag vocabulary) |
| `benchmarks/prior_rounds/library/round_NN.{json,md}` | Each round's library and its rationale |
| `benchmarks/prior_rounds/update_policy.json` | The prior designer's update policy (provisional) |
| `artifacts/prior_rounds/library_profiles/round_NN/` | Library profiles and comparisons (designer material) |
| `artifacts/prior_rounds/library_candidates/round_NN/` | `library optimize`'s input bundle, profiles, decision, proposal, and any `override.json` (designer and user material) |
| `artifacts/prior_rounds/probes/round_NN.json` | Development probe results for `library optimize` (optional) |
| `benchmarks/prior_rounds/agents/{prior-designer,heldout-challenger,reserve-author}.md` | The barrier roles' instructions (`barrier run` appends them to Claude Code's system prompt) |
| `$OCI_ROUNDS_WORKSPACE/` (default `/tmp/oci_rounds`) | Clean rooms, the designer's clone, and `.barrier/` (self-test record, `./run` logs, designer patches) |
| `benchmarks/prior_rounds/burned/round_NN/` | Folded programs and plugins |
| `benchmarks/prior_rounds/methods_round_NN.json` | Each round's methods file |
| `benchmarks/prior_rounds/baseline_hparams_{raw_x_round_NN,text_stream,explicit}.json` | The rounds' baseline settings (`baseline_hparams_raw_x.json`: the interim raw-X settings) |
| `benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json` | Their tuning grid |
| `benchmarks/prior_rounds/baseline_provenance/{raw_x_round_NN,text_stream,explicit_multimodal}.json` | The installed tuning provenance of the settings files |
| `benchmarks/rounds_ledger.jsonl` | Append-only, float-free ledger |
| `docs/design_notes/prior_rounds/round_NN_preregistration.md` | Each round's pre-registration |
| `artifacts/prior_rounds/round_NN/`, `artifacts/prior_rounds/reserve/`, `artifacts/prior_rounds/feedback/` | Visible inputs and val results, sealed-split inputs (`SEALED`), aggregate feedback (with the typed `round_NN_designer_feedback.json`) |
| `$OCI_HELDOUT_ORACLE_ROOT/prior_rounds/` | Sealed programs, oracles, and results |
