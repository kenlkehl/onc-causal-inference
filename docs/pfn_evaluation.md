# Evaluating the causal foundation models

This page describes how the in-context causal foundation models (the tabular
`SparseTabularCausalPFN` in `oci/tabular_pfn/` and the multimodal
`MultimodalTabularPFN` in `oci/longitudinal/multimodal_pfn.py`) are evaluated
against classical baselines, and how the held-out cohorts for that evaluation
are generated. The generator's design is specified in
[the held-out benchmark specification (`2026-12-09`)](design_notes/heldout_benchmark_spec_2026-12-09.md).

## Tiers

| Tier | Data | Use | Who sees metrics |
|---|---|---|---|
| Development | Suites 1–4, Eval 1 and 2, the S0 development seeds | continuity with earlier experiments | everyone; reported as development results |
| Validation | `heldout_2026-12-09` `validation` arm (all four generators) | baseline tuning, validation diagnostics | everyone |
| Round val | a prior round's val split: tabular cohorts of its accepted programs and its program draws on the `validation` arm ([prior rounds](prior_rounds.md)) | tuning and diagnostics within the round | everyone |
| Round test | the round's test split: tabular cohorts and program draws on `test_iid` | scored once per round (`prior_round_NN_test`); metrics only at `unseal --round N` | nobody until that unseal |
| Reserve | reserve programs (tabular cohorts and program draws on `test_shift`) plus the designed draws of `test_iid` and `test_shift` | scored every round (`prior_reserve_round_NN`) | nobody until the user asks to unseal it |

`benchmarks/pfn_tiers.json` gives every generator and purpose its own seed
range (`oci/evaluation/tiers.py`): training streams use even episode seeds,
evaluation streams odd ones, and the `selection` (checkpoint choice during
training) and `validation_final` purposes never overlap. The Nemotron held-out
designs are split by a salted hash of the design ID into a selection quarter
and a validation remainder. `assert_not_test_tier` refuses to read any path
under a `SEALED` marker unless the caller is the sealed evaluator.

## Metrics and baselines

`oci/evaluation/cate_metrics.py` scores each cohort (one context and its query
rows) and aggregates cohorts with equal weights:

* `cate_rmse`, its decomposition into the ATE error (`ate_abs`, `ate_bias`)
  and the `centered_rmse` of the deviations from each side's mean;
* `het_skill = 1 − Σ((p − p̄) − (t − t̄))² / Σ(t − t̄)²` on cohorts with real
  heterogeneity (a constant prediction scores 0), Pearson and Spearman
  correlations (a collapsed prediction scores 0, and the collapsed fraction is
  reported), and `false_het_sd` on null cohorts;
* `pooled_het_skill`, the same ratio pooled over the non-null cohorts (one minus
  the summed centered squared error over the summed true centered sum of
  squares), so that a cohort whose true effects barely vary cannot dominate
  the mean the way its unstable per-cohort ratio can;
* risk and propensity RMSE and interval coverage and width where a method
  reports them.

Two reference rows accompany every table: a zero prediction and the oracle
constant ATE. Confidence intervals come from a two-stage cluster bootstrap
with 10,000 replicates (`--n-boot`): patient worlds with replacement, then
data-generating draws with replacement within each drawn world. A world is a
`longitudinal` corpus together with the `notes_only`, `longitudinal_no_pros`,
and `pros_only` corpora derived from it, which reuse its patients and query
rows (the reader takes the parent from each corpus's
`corpus.json` `derived_from`; `CohortSpec.cluster_key`, recorded as each
record's `corpus_id`). A draw's cohorts (its context sizes, which share the
corpus's query patients and the draw's true effects) are resampled together,
and each replicate is the equal-weight mean of the cohorts drawn (for
`pooled_het_skill`, the pooled ratio over them). Paired method differences are
bootstrapped the same way and carry two-sided bootstrap p-values, the smallest
of which is `2 / (n_boot + 1)`. Every pooled interval and p-value, the
generator slices included, uses these clusters. The primary endpoints,
Holm-adjusted within each arm, are:

* **P1**: the `pooled_het_skill` of each foundation model (`SparseTabularCausalPFN_2026-12-09`, `MultimodalTabularPFN_2026-12-09`), tested against 0;
* **P2**: each foundation model's paired CATE RMSE minus the methods file's `primary_comparator` (`causal_forest_explicit`);
* **P4**: each foundation model's paired CATE RMSE minus `reference:zero`.

In addition to overall arm, generator (`notes_only`, `longitudinal`, `longitudinal_no_pros`, `pros_only`), and context-size breakdowns (corpora have different pools, so sizes are bucketed by `sealed_report.context_size_label`: sizes up to 800 on their own, then 801-2,000, 2,001-5,000, 5,001-10,000, and 10,001-20,000, per arm and generator and per arm over all generators as `ARM:size:BUCKET`, so that every large-cohort bucket pools several patient worlds), reports tabulate mechanism-family subgroups (`V`, `S`, `L`, `E1`, `E2`, `P1_burst`, `P2_dropout`, `P3_cross`) and query-row SES-barrier equity strata (`equity_ses_low`: `ses_barrier_score == 0`, `equity_ses_high`: `ses_barrier_score >= 2`, reporting `cate_rmse`, `ate_bias`, `ate_abs`, `pred_mean`, and `false_het_sd`). A stratum record's `null_draw` says whether the whole cohort's true ITE is null, and its `false_het_sd` is reported only on null draws (a draw whose effect is merely constant within the stratum reports none). The strata come from `ses_barrier_score` in each corpus's `oracle/world.parquet`, which every corpus of the four generators must have: a missing table, column, or value is an error rather than a dropped stratum, and the table's SHA-256 enters the recorded oracle hashes.

The primary endpoints and the main tables (per arm, per arm and generator, and
per arm, generator, and context-size bucket) use the true ITE on primary cells only
(`dgp_cell` `primary`). Secondary cells are never pooled with them: each is
summarized on its own (groups `ARM:CELL` and `ARM:CELL/GENERATOR`) under the
true ITE, and under the estimand the cell exists for, which is scored only
there. That estimand is `identified` (`true_ite_identified`, wherever it
differs from the true ITE: the MNAR and latent-frailty cells) or `in_overlap`
and `outside_overlap` (the true ITE on the query rows with `true_in_overlap`
true or false, without the cohort-level ATE: the structural-positivity cells),
in groups `ESTIMAND:ARM:CELL`.

`oci/evaluation/cate_baselines.py` holds the classical baselines, preprocessed
on context rows only: arm means, a constant cross-fitted AIPW ATE, T-, R-, and
DR-learners with elastic-net or histogram gradient-boosting nuisances, and a
causal forest, grown serially because threaded tree fitting changes its
predictions in the last bits from run to run. The doubly robust and R-learners clip cross-fitted propensities
to `propensity_clip` (default 0.02–0.98). An integer setting may scale with the
rows a learner is fitted on, `{"coef": c, "power": p, "min": a, "max": b}`
resolving to `clip(round(c · n^p), a, b)`, so leaf sizes can follow the context
size.

The preprocessing (`ContextPreprocessor`, `context_preprocessor_v2`) fits on the
context rows: a column enters with its context mean imputed and standardized when
it has at least two observed values with nonzero variance, and its missingness
indicator enters, centered and scaled by context statistics, whenever the column
is missing on some but not all context rows, so a column that is constant where
observed but informatively missing still contributes its indicator. A context with
no usable value or indicator gives every learner one constant zero column, so
predictions stay finite and constant. Each suite's recorded identity carries the
preprocessing version (`format_version` 2), so earlier predictions never resume
under it, and `scripts/tune_cate_baselines.py` records it and refuses to reuse
predictions made with another. `split_feasibility` (and `infeasible_splits`)
report, per baseline and context size, the rows each tree stage is fitted on and
whether they reach `2 × min_samples_leaf`, from the settings and sizes alone
(balanced arms assumed): the causal forest's honest trees split half of a 45%
subsample, the T-learner's outcome models one arm, the R-learner's nuisances the
training rows of a cross-fitting fold and the DR-learner's outcome models one arm
of them, and the final models every context row; a gradient-boosting stage with
early stopping also loses its holdout. A stage that cannot split predicts a
constant.

The baselines run as two suites, each a `baselines` entry of the methods file
with its own featurizer and settings file:

| Suite | Featurizer | Settings | Baselines |
|---|---|---|---|
| `baselines_text_stream` | `oci.evaluation.sealed_featurizers:text_stream` (`text_stream_v2`): TF-IDF SVD of the notes (left out only when no context note has a token, as on the empty text of `pros_only`; any other vectorizer failure is an error), the most recent value of every `words number` pair, the 220-d structured modality summary, and the 64-d presence/burstiness vector | `benchmarks/baseline_hparams.json` | all nine, under their own names |
| `baselines_explicit_multimodal` | `oci.evaluation.sealed_fm_methods:explicit_multimodal`: the explicit multimodal matrices (`multimodal_presence_2026-12-09`) that `SparseTabularCausalPFN` conditions on (same backbone, preset, presence/burstiness block, note cadence, and per-patient encodings) | `benchmarks/baseline_hparams_explicit.json` | arm means, the gradient-boosting T-, R-, and DR-learners, and the causal forest (the `explicit_multimodal` suite of `benchmarks/baseline_tuning_v2.json`), named with `_explicit` |

The elastic-net learners run only on the `text_stream` suite's features; on the explicit
multimodal matrices (hundreds of columns) their nuisance cross-validation would
cost more than every other method together. The P2 comparator is the causal
forest on the explicit multimodal matrices (`causal_forest_explicit`), so P2
compares each foundation model with a classical estimator given exactly its
explicit features. Both featurizers fit every piece on the cohort's context
rows. With `--jobs` above 1 a suite's cohorts are featurized in the main process
in cohort order (so `ExplicitMultimodalFeaturizer`, which needs a GPU, encodes
each corpus once) and fitted in worker processes.

Settings may change only on the validation tier. Each settings file has a
`status`: `scripts/tune_cate_baselines.py run` writes `"status":
"validation_tuned"` into the files it selects from the grid declared in advance
in `benchmarks/baseline_tuning_v2.json`, and the sealed test tier refuses any
other status. The bundled files are `"status": "interim_untuned"`: the
`text_stream` settings were selected on the earlier `heldout_v1` validation arm
by the one-suite grid `benchmarks/baseline_tuning_v1.json` (archived; its
methods file is gone, so `run` refuses it), and the explicit file uses the same
settings for its five baselines. Tuning on the `heldout_2026-12-09` validation
arm replaces both. The v2 grid:

* tuning cohorts: in each validation corpus, the 3 of the 12 scheduled draws
  with the smallest salted SHA-256, at every context size (a quarter of the
  scheduled validation cohorts; supplement draws never enter), scored on their
  primary cells;
* candidates: per suite and baseline, the product of its listed settings, the
  first being the setting the v1 grid selected and the others row-scaled leaf
  sizes for the forest and gradient-boosting learners;
* selection: per suite, the lowest equal-weight mean CATE RMSE on the scored
  tuning cohorts, with ties going to the earlier candidate.

The script featurizes each tuning cohort once per suite (one task per corpus;
`--feature-jobs 1` for the GPU featurizer), fits every candidate on the cached
matrices, and writes `report.md`, `report.json`, and one
`baseline_hparams_selected_<suite>.json` per suite. A cohort's causal-forest
candidates, which differ only in leaf size and depth, share one nuisance fit
and refit only the final forest; the predictions equal those of separate fits.
`--reuse-from` copies an earlier tuning run's predictions for every candidate
whose resolved settings, featurizer entry, and cohort feature matrices are
identical, except the baselines named in `--refit`. `scripts/tune_cate_baselines.py
holdout --results RESULTS.json` summarizes a validation run's primary cells on
the cohorts outside the tuning subset, on the tuning cohorts, and on all
cohorts; validation results for the baselines are reported both ways.

The prior rounds tune their own settings files with
`benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json` (schema
`oci_baseline_tuning_v3`; [prior_rounds.md](prior_rounds.md), "Baseline
settings"), since `benchmarks/baseline_tuning_v2.json` is pinned by the single
run's pre-registration. A v3 suite names its `source`: `heldout` (the
validation arm's designed draws, with the v2 tuning cohorts) or `tabular` (a
round's visible val split of tabular cohorts, `--round N` or `--tabular-dir
DIR` holding `tabular/` and `tabular_oracle/`: for each val spec the
`tabular_source.draws_per_spec` draws with the smallest salted SHA-256, at
every context size; its truths load only after the input reader is closed and
the predictions' digest verifies). One run tunes suites of one source. A suite
may replace the grid's candidates for a baseline (`candidates`) and names the
settings file its selection replaces (`settings_file`). With
`selection_requires_splits`, only candidates whose every tree stage can split
at every context size of the suite's `feasible_context_sizes` and of its scored
cohorts are eligible (`oci.evaluation.cate_baselines.split_feasibility`); every
report lists each candidate's infeasible stages. Beside each selected file of
such a suite, `run` writes `baseline_provenance_<suite>.json`. It ties the selected
file's SHA-256 to the suite, the grid, the report, and the inputs the reader read:
the val split's round and tabular manifest, or the validation arm's designed-draw
inputs. `python -m oci.rounds prereg` verifies the installed records
([prior_rounds.md](prior_rounds.md), "Baseline settings").

`oci/evaluation/pfn_inference.py` adds statistical inference to the PFNs:
cross-fitted nuisances, an AIPW ATE with an influence-function interval, and
the best linear projection test. Each primary group of a validation or
unsealed report also tabulates interval coverage and width for the methods
that give intervals: the ATE intervals of the foundation models, the doubly
robust baselines, and the causal forest (scored against the context rows' mean
true ITE), and the forest's per-patient CATE intervals.

The development scripts report the same harness:
`oci.tabular_pfn.cli evaluate`, `oci.longitudinal.multimodal_pfn evaluate`,
`oci.longitudinal.mmai_v23 evaluate`, `scripts/eval_multimodal_suite.py`
(classical baselines on Suites 2–4; `--baselines`, `--no-baselines`), and
`scripts/eval_n5000_raw_notes.py` (predictions are frozen and hashed before the
oracle columns are read) each add a `harness` block.

`scripts/eval_n5000_raw_notes.py` runs one frozen TinyOncBERT pass per note
representation (`note_chunk_tokens`, sentence balancing, `max_sentences`,
`sent_max_length`), which is part of each feature signature (`+chunk64` in its
tag), so models with different note units never share an encoding or a fold
projection. The cohort text carries no note dates, so its notes are undated by
default, and methods whose features read note days (the cadence block, the
timeline columns under `note_timeline_day_from_index`, and the end-to-end note
stream) are flagged `note_timing: "undated"`. `--dated-notes-run RUN_DIR` reads
the cohort from a dated-notes run's `input/analysis_cohort.parquet` after
checking its SHA-256 against the run's manifest and takes each note's relative
day from its header (`verified_dates`); `--synthetic-note-days` gives undated
notes a 30-day spacing ending on day zero and flags it
(`synthetic_30_day_spacing`). The note encoder refuses notes without a usable day
(`compute_note_days`); the undated default is its one caller that passes the encoder's 30-day
fill for the note stream's days (`undated="synthetic_spacing"`), and those methods carry the
`note_timing: "undated"` flag. The note timeline and cadence columns read days by the same rule
and refuse undated notes, so in the undated default the script gives their day-reading columns
no days (zero span, recent-note counts, and cadence; `note_meta_blocks`). Before any prediction, each Stage-2 catalog variant
must have its file in every outer fold (a variant with none is skipped and
reported; partial coverage stops the run), and each method's out-of-fold
predictions must cover every patient exactly once with finite values before they
are frozen.

## Generating held-out cohorts

`heldout_bench/` (a top-level package outside the wheel) generates the
validation and sealed-test cohorts. It never imports `oci` or `synthetic_data`
and uses its own contexts, mechanisms, records, and HTTP clients. Each patient
gets an event-driven record: a simulated timeline of primary-care, oncology,
nursing, social-work, telephone and portal, emergency, and inpatient
encounters, lab draws, and pathology and imaging reports, whose cadence follows
the patient's latent burden, frailty, and access, with daily notes through every
admission, triage calls that raise the next day's emergency-visit odds, and
emergency vital signs that follow the presenting complaint. Every note-bearing
encounter becomes one note (about 35 per patient at the median and 40 on
average, with a long tail), and the records follow the realism contract in
[`record_realism_targets_2026-12-11.md`](design_notes/record_realism_targets_2026-12-11.md)
(about 12,000 words per patient at the median). A note is a list of sections:
narrative sections the writer writes, sections copied verbatim from earlier
notes (history, report diagnoses, the admission history), and sections code
imports from the record (lab tables with reference ranges and earlier results,
vital signs, medication and problem lists, review-of-systems and examination
templates, boilerplate). The plan fixes which facts each narrative section
states; the writer sees earlier notes' encounter summaries and the previous
same-family note's narrative, never their values, and returns
`[[Section name]]`-delimited text that QC checks before the note is assembled.
Only `longitudinal` is rendered; `notes_only` keeps its notes, drops the
structured modalities, and takes its table values from what the notes state.

Corpora come in different sizes. Each has 200 fixed query rows and a context
pool; the pools of an arm's corpora are spaced geometrically from 2,000 to
20,000 (8 validation corpora, 67,820 kept patients; 12 corpora in each test
arm, 99,710 each), dealt so that every context spans small to large pools. A
corpus's context cohorts are the grid sizes 100, 200, 400, 800, 2,000, 5,000,
and 10,000 below its pool, plus the whole pool, drawn from a fresh permutation
of the pool for each draw (disjoint blocks while they fit). `python -m
heldout_bench.cli layout --arm ARM` prints every corpus's pool, query rows,
cohort sizes, and block bound; the arm manifest and each `corpus.json` record
the pool, query rows, and cohort sizes, and the sealed reader checks every
cohort against them.

The note writer is any chat model reached through an OpenAI-compatible server
(`--writer openai`, the default; for example vLLM serving an open-weights model)
or a Claude endpoint of a Databricks Unity AI Gateway (`--writer databricks`,
authenticated by the Databricks CLI login of `--databricks-profile`, default
`unity-gateway`). It should be a model family used nowhere in training or
tuning, and one writer with one set of sampling settings writes the validation
arm and both test arms. The writer guard checks the served model before any
request: it always refuses Nemotron, Gemma, gpt-oss, and Qwen-family models
(by served name, by the `root` a name aliases, and by each response's `model`),
accepts Claude and Inkling models, and accepts any other family only when it is
declared with `--allow-other-writer`; the identity it records goes into each
corpus manifest. [Note-writer servers](note_writer_servers.md) lists the servers
in use, each model's chat-template behavior, and measured costs. Four generators produce each arm in the Suite 2 row schema:
`longitudinal` (rendered), plus `notes_only`, `longitudinal_no_pros`, and
`pros_only` (derived deterministically from `longitudinal` at no extra LLM
cost).

```bash
# Dry run with the echo writer (any non-default input root)
python -m heldout_bench.cli generate --arm pilot --generator all --input-root /tmp/hb_dry --fake-writer
# Per-corpus pools, query rows, and cohort sizes of an arm (counts only)
python -m heldout_bench.cli layout --arm validation
# Pilot with the real writer, then its throughput and QC report
WRITER="--writer openai --base-url http://HOST:8000/v1 --model SERVED_MODEL_ID"
# or, for a Claude endpoint of the Databricks gateway:
# WRITER="--writer databricks --model FULL_GATEWAY_ENDPOINT_NAME"
python -m heldout_bench.cli generate --arm pilot --generator all $WRITER
python -m heldout_bench.cli finalize --arm pilot
python -m heldout_bench.cli report --arm pilot
# Validation arm (resumable; --generator and --corpus restrict the work)
python -m heldout_bench.cli generate --arm validation --generator all $WRITER
python -m heldout_bench.cli finalize --arm validation
python -m heldout_bench.cli verify --arm validation
# After the specification is approved: record its hash and the code hash
python -m heldout_bench.cli freeze
# Test arms (need the freeze record and the sealed root; output is counts and hashes)
export OCI_HELDOUT_ORACLE_ROOT=/path/outside/the/repository   # holds a SEALED marker file
python -m heldout_bench.cli generate --arm test_iid --generator all $WRITER
python -m heldout_bench.cli finalize --arm test_iid
python -m heldout_bench.cli generate --arm test_shift --generator all $WRITER
python -m heldout_bench.cli finalize --arm test_shift
```

All secondary cells (`secondary_mnar`, `secondary_latent`, `secondary_positivity`)
live directly in each arm's balanced `draw_schedule` (no separate supplement pass
is needed).

`generate` options for the writer: `--writer openai` (`--base-url`, `--model`
as the served model ID, `--api-key-env`, `--temperature` default 0.8, `--top-p`
default 0.95, and `--request-extra` for a JSON object of extra request fields
such as `'{"chat_template_kwargs": {"enable_thinking": false}}'`, which may not
replace a field the generator sets, and `--skip-reasoning`, which ends every
request with an empty assistant message the server continues so that a
reasoning model writes its answer with no hidden reasoning segment; the writer
check refuses a server whose probe reply still reasons, and a later reply with a
reasoning block the server returns apart from the answer keeps its visible
answer for QC, drops the reasoning, and counts toward the corpus's
`reasoning_dropped`) or `--writer databricks` (`--model` as the
full gateway endpoint name, `--databricks-profile`, `--databricks-host`,
`--effort` default `low`; Claude 5.5 models take no temperature, top-p, or
seed, so a rerun is byte-identical only from the request cache);
`--max-tokens` (default 3,072 for `openai` and 4,000 for the gateway, which
counts thinking), `--max-repairs` (repair requests per attempt at a failing
note, default 3), `--max-restarts` (fresh attempts at a note whose repairs are
exhausted, default 2), `--narrative-length-scale` (a writer length
calibration: each narrative section's requested word target is its planned
words times this scale, default 1) with per-note-type overrides
`--narrative-length-scale-type TYPE=SCALE` (repeatable; the scales change only
the stated targets, never a plan, fact, or QC check, and corpus.json records
them under `render_settings`), `--workers` (concurrent patients, default 32),
`--allow-other-writer`, and `--fake-writer` (echo writer for dry runs). The
measured settings for Inkling 2 Mini are in
[note_writer_servers.md](note_writer_servers.md). A
patient whose note still fails QC after its restarts is dropped; a corpus
renders further blocks of patients until it has its kept patients, and its
`drop_rule_met` flag records whether at most 10% of the rendered patients were
dropped. `finalize` and `verify` refuse an arm with a corpus that dropped more
than 10% (the arm manifest's `drop_rule` lists each corpus's drop fraction). The `report` subcommand prints, per rendered corpus, the
first-attempt fact pass rate, repairs by reason, restarts, drops, truncations,
tokens, notes per kept patient, planned notes per patient, the kept fraction by
planned-note-count bucket, patients per hour, and the kept patients' notes and
words per patient, the writer's share of the words, and words by note type.

Inputs go to `artifacts/heldout_2026-12-09/{arm}/` (`--input-root`). Validation
and pilot oracles sit beside their inputs; test-arm oracles, render caches, QC
details, and the test seed entropy live under
`$OCI_HELDOUT_ORACLE_ROOT/heldout_2026-12-09/`. Requests are cached by their
SHA-256, so an interrupted `generate` resumes and a rerun is byte-identical.

## The sealed evaluator

`python -m oci.evaluation.sealed` predicts, freezes, and scores methods listed
in a methods file (schema `oci_sealed_methods_v1`; `oci/evaluation/sealed_methods.py`):

```json
{"schema_version": "oci_sealed_methods_v1", "primary_comparator": "causal_forest_explicit",
 "methods": [{"name": "baselines", "kind": "baselines", "spec": "benchmarks/baseline_hparams.json",
              "featurizer": {"kind": "python", "factory": "oci.evaluation.sealed_featurizers:text_stream"},
              "role": "baseline"}]}
```

The foundation models run through two factories in
`oci/evaluation/sealed_fm_methods.py`. `benchmarks/sealed_methods_2026-12-09.json`
lists the single-run sealed methods: both baseline suites (`baselines_text_stream`
and `baselines_explicit_multimodal`), `SparseTabularCausalPFN_2026-12-09` (final checkpoint),
and `MultimodalTabularPFN_2026-12-09` (final checkpoint).

| Factory | Method | Features |
|---|---|---|
| `oci.evaluation.sealed_fm_methods:sparse_tabular_causal_pfn` (`run_dir`, `checkpoint`: `final` = `checkpoint.pt`, `feature_preset`, `backbone`, `crossfit_folds`, `device`) | `SparseTabularCausalPFN` zero-shot | `ExplicitMultimodalFeaturizer` (`multimodal_presence_2026-12-09` by default): 220-d structured summary, 64-d within-modality & cross-modal presence/burstiness block, 26-d note timeline & cadence block, TinyOncBERT `SentKM-256`, `[MASK]`-anchored `NumKM-128`, and deduplicated clinical `TFIDF-192` |
| `oci.evaluation.sealed_fm_methods:multimodal_tabular_pfn` (`run_dir`, `checkpoint`: `final` by default, `crossfit_folds`, `device`, `backbone`) | `MultimodalTabularPFN` | Its checkpoint's own explicit feature preset plus its 32 learned presence-aware 4-d cross-modal temporal columns through the hybrid head, routing cleanly across `notes_only`, `longitudinal`, `longitudinal_no_pros`, and `pros_only` |

Both factories:

* fit every feature (concepts, vocabulary, scaling) on the cohort's context rows
  only;
* report the per-arm posterior means and SDs and the propensity for the query
  rows;
* add a cross-fitted AIPW ATE interval (5 folds by default, `crossfit_folds: 0`
  turns it off), which re-conditions the head on context folds and reuses the
  cohort's label-free features;
* under a feature preset with a retention floor (`min_chunk_retention > 0`:
  `multimodal_presence_chunks64_rich_2026-12-11`, the prior rounds' explicit
  features and the round-1 Stage-3 recipe's preset), count each patient's kept
  and total note chunks under the preset's 2,048-unit cap and stop with a
  `ValueError` unless 90% of the cohort's context and query patients keep 95% of
  them (`note_numbers.check_chunk_retention`), on `longitudinal`, `notes_only`,
  and every other corpus. The error gives the cohort's retention quantiles; on
  sealed tiers `predict` replaces it with counts only (`METHOD: note-unit
  retention check failed: N of M patients below 95% retention; cap K`) and drops
  the original exception. The same preset removes each note's leading
  `[Day N]` header before any text feature reads it, since no training corpus
  carries one (`docs/longitudinal_model.md`, "Day markers").

`predict` writes each such cohort's retention summary beside its predictions
(`cohorts/<digest>.features.json`, outside the prediction digest; the same for
the `explicit_multimodal` featurizer of a baseline suite) and, when a method is
frozen, the aggregate in `feature_report.json` (cohorts, cohorts and patients
truncated, the lowest, median, and highest cohort `p10` (the retention that 90%
of the cohort's patients reach), the lowest patient
retention, and the largest 90th percentile of chunks per patient). The console
shows the counts, and on unsealed tiers the lowest and median cohort `p10`.

TinyOncBERT encodes one patient at a time, and the encodings are cached in host
memory for the current corpus. A patient's encoding therefore depends only on that patient,
and a cohort's features do not depend on which cohorts were predicted first. A cohort's
merged features also stay in host memory: the explicit columns move to the GPU, and the
temporal encoder moves its note stream one block of patients at a time (the same values as
encodings kept on the GPU), so cohorts of 20,000 patients fit.
The identity records the checkpoint SHA-256, the backbone SHA-256, and the
numerics format (`format_version`). Run these methods with `--jobs 1` on a GPU.
By default (`deterministic: true`) the adapters switch PyTorch to deterministic
algorithms with a fixed cuBLAS workspace, so repeated runs on the same GPU type
and software give identical prediction digests.

```bash
# Validation (or pilot): predict, freeze, verify, score, and print the report
python -m oci.evaluation.sealed run --tier validation --run-kind val_2026-12-09 \
  --methods benchmarks/sealed_methods_2026-12-09.json
# Sealed test (single run: sealed_2026-12-09)
python -m oci.evaluation.sealed run --tier test --run-kind sealed_2026-12-09 \
  --methods benchmarks/sealed_methods_2026-12-09.json \
  --preregistration docs/design_notes/pfn_sealed_preregistration_2026-12-09.md
python -m oci.evaluation.sealed status
python -m oci.evaluation.sealed unseal
```

For paired validation on the same underlying people, labels and full-chart
targets, use the [documentation shift methods](design_notes/stream_c_documentation.md#paired-validation)
in a separate run. These comparisons quantify sensitivity to exported chart
availability. They leave the reference benchmark and the sealed protocol unchanged.

Each run reads only the input files (an allow-list of columns, every file
checked against the arm manifest), writes per-cohort predictions and their
SHA-256 digest, re-verifies them, closes the input reader, and only then loads
the oracle. On the test tier the console and logs show counts and hashes only
(a float in any message is an error); metrics are written to
`$OCI_HELDOUT_ORACLE_ROOT/sealed_results/sealed_2026-12-09.json`, and the ledger
`benchmarks/sealed_ledger.jsonl` records the checkpoint, manifest, tier
registry, pre-registration (path and SHA-256), Part B, freeze-record,
baseline-settings, and evaluation-code hashes and `n_boot` with the git state
and prediction digest; the results file records `n_boot` and the SHA-256 of
every oracle file read (draw tables, metadata, and `world.parquet`).
`sealed_2026-12-09` is sealed once. The prior rounds supersede its test tier for model
development: the designed `test_iid` and `test_shift` draws are scored only inside the rounds'
reserve ([pre-registration deviation log](design_notes/pfn_sealed_preregistration_2026-12-09.md)).

Before a test-tier seal scores anything it checks the protocol: a clean,
committed working tree, a committed `--preregistration`, `--n-boot` equal to
the pre-registered 10,000, and the pre-registration's Part B. Part B holds one
fenced `json` block (schema `oci_preregistration_part_b_v1`,
`oci.evaluation.sealed.parse_part_b`) with three maps from a name to a SHA-256:

| Map | Keys | Checked against |
|---|---|---|
| `checkpoint_sha256` | each scored foundation model's methods-file name | the `checkpoint_sha256` of the method identity (the same set of methods) |
| `file_sha256` | repository-relative paths: both baseline-settings files and `heldout_bench/FREEZE.json` (others may be added) | the files' SHA-256s; every settings file the methods file references must be listed and carry `"status": "validation_tuned"`, and every scored test arm's manifest must carry `heldout_bench/FREEZE.json` as its `freeze` record |
| `arm_manifest_sha256` | export arms (`validation`) | `ARM/manifest.json` under the export root |

The seal refuses while any value is `pending` or disagrees. `unseal` (options
`--preregistration`, default the path the ledger entry records, and `--n-boot`,
default the recorded value) refuses when the pre-registration no longer hashes
to the ledger's `preregistration_sha256`, when the results file no longer
matches its ledger hash, or when `--n-boot` differs from the recorded value;
otherwise it writes the full report covering primary endpoints (Holm-adjusted
`P1`/`P2`/`P4`), generator slices, mechanism-family subgroups, secondary cells,
and SES-barrier equity strata.

### Program draws and round runs

The prior rounds add program-mechanism draws to the `heldout_2026-12-09` arms
(`python -m heldout_bench.cli add-draws`, `"draw_source": "program"`, named
`{prefix}{program_sha256[:12]}_d{k:02d}`). `HeldoutInputReader` leaves them out unless a caller
names their prefix (`include_prefixes`), so the single-run evaluation and baseline tuning read
the designed draws only. A program cohort is kept only when each arm of its context has at least
two patients and both outcome values. The sealed evaluator takes its run kinds from a registry:
`oci.rounds` registers `prior_round_NN_test` (tier `round_test`) and `prior_reserve_round_NN`
(tier `round_reserve`), each with its own reader (the heldout reader with a prefix filter, or
`TabularCohortReader` for tabular program cohorts), truth loader, and pre-registration check
(Part B schema `oci_prior_round_part_b_v1`; a round endpoint's primary interval is program-level,
while the single run's endpoints keep the cluster bootstrap). Both foundation-model factories pass the
missingness masks of the context and query rows to the model. The protocol is
[docs/design_notes/prior_rounds_protocol.md](design_notes/prior_rounds_protocol.md).

### Oracle-covariate ceilings

`python -m oci.evaluation.sealed ceiling` runs the methods of an
oracle-covariate methods file on each cohort's true patient characteristics
instead of its records, scores them like any run, and with `--compare` reports
per-cohort paired differences from an ordinary run of the same methods. The
covariates come from the `oracle/world.parquet` table beside each corpus's
oracle, in one of two forms, named by the methods file's `covariates`:

| `covariates` | Methods file | Run kind | Covariates |
|---|---|---|---|
| `documented` | `benchmarks/sealed_ceiling_documented_2026-12-09.json` | `documented_covariate_ceiling` | What a perfect reader of the record would extract: raw documented note characteristics (including explicit SES variables, with undocumented values masked, and the six note-contact counts that telephone, portal, nursing, and social-work notes state: `phone_contact_count_180`, `triage_call_count_90`, `portal_message_count_180`, `nursing_contact_count_180`, `social_work_note_count_180`, `days_since_triage_call`), plus generic input-derived `patient_summary_vector` (220-d), `patient_presence_vector` (64-d), and 26-d note timeline/cadence (with `pros_only` restricted strictly to PRO-modality features and `longitudinal_no_pros` excluding PROs) |
| `engineered` | `benchmarks/sealed_ceiling_engineered_2026-12-09.json` | `engineered_covariate_ceiling` | Every column except identifiers (`patient_id`, `patient_index`, `is_query`), documentation flags, and latent variables (`latent_*`, which no record states): raw values plus derived clinical/SES indices (`ses_barrier_score`, CrCl, frailty, bands) and observed modality/presence summaries (strictly generator-matched on `longitudinal_no_pros` and `pros_only`) |

The gap between the ordinary run and the documented ceiling is accuracy lost
turning records into features (text representation and extraction); the gap
between the documented and engineered ceilings is what the mechanism's own
derived features add for the estimator; what remains in the engineered
ceiling is the estimator's own error. In the latent-frailty cells both
ceilings reach only the identified effect. Categorical columns are one-hot
encoded over the levels in the context rows; a column missing for any row (an
undocumented value, time since discharge) gets a missingness indicator and the
context median; columns constant over the context rows are dropped.

Reading true covariates before predicting is the one deliberate exception to
the input/oracle separation, so it has its own command, reader
(`OracleCovariateReader`), and output directory
(`artifacts/heldout_eval/<tier>/<run kind>/` by default). The factories in
`oci/evaluation/sealed_ceiling.py` refuse ordinary cohort inputs, so they fail
inside `predict` or `run`, and a methods file whose entries do not all use its
`covariates` is refused. On the test tier the command runs only after `unseal`
has been logged, and writes under `$OCI_HELDOUT_ORACLE_ROOT/unsealed/<run kind>/`.
Both methods files list both baseline suites' settings on the true covariates,
`SparseTabularCausalPFN_2026-12-09`, and the tabular head of
`MultimodalTabularPFN_2026-12-09` (`compare_to` names a method's counterpart in
the ordinary run).

| Factory | Method |
|---|---|
| `oci.evaluation.sealed_ceiling:oracle_covariates` (`covariates`) | Featurizer for a `baselines` entry |
| `oci.evaluation.sealed_ceiling:sparse_tabular_causal_pfn` (`run_dir`, `checkpoint`, `crossfit_folds`, `device`, `covariates`) | `SparseTabularCausalPFN` zero-shot on the true covariates |
| `oci.evaluation.sealed_ceiling:multimodal_pfn_head` (`run_dir`, `checkpoint`, `crossfit_folds`, `device`, `covariates`) | `MultimodalTabularPFN`'s tabular head alone (no text, no learned columns) on the true covariates |

```bash
for kind in documented engineered; do
  python -m oci.evaluation.sealed ceiling --tier validation \
    --methods benchmarks/sealed_ceiling_${kind}_2026-12-09.json \
    --compare artifacts/heldout_eval/validation/val_2026-12-09/results.json
done
```

`--only` predicts the named methods without scoring (rerun without it to
score); predictions resume like `predict`. The results file records the
SHA-256 of every true-covariate table read, and each comparison is written as
`comparison_<run_kind>.md` and `.json` beside it: on primary cells per arm,
per context size, per generator, and per generator and size, and for each
secondary cell per arm, the notes and covariate means and their paired
difference with a cluster-bootstrap interval.
