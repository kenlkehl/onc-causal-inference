# CLAUDE.md — OCI repository guide

## Purpose

OCI (Oncology Causal Inference) estimates treatment effects from clinical text
with a two-stage, science-first workflow:

1. **Stage 1** fits up to ten independent text-model architectures on each
   outer training fold and freezes their evidence (which parts of the record
   relate to treatment, outcome, or treatment-effect variation).
2. A **handoff** (`handoff/evidence.jsonl`) passes only the selected
   architectures' evidence to Stage 2.
3. **Stage 2** turns the evidence into named variables with an interpretation
   LLM, extracts them from every patient's text with an extraction LLM, selects
   confounders and effect modifiers with the deterministic `multi_model`
   procedure, and estimates CATEs and the AIPW ATE on outer held-out patients.
4. **Post-hoc evaluation** compares frozen outputs with oracle truth on
   synthetic data without letting oracle columns reach discovery or fitting.

User documentation: `README.md` (entry point) and `docs/` — `glossary.md`,
`how_it_works.md`, `stage1_architectures.md`, `stage2_selection.md`,
`configuration.md`, `serving.md`, `note_writer_servers.md`, `optional_extensions.md`,
`synthetic_data.md`, `longitudinal_model.md`, `longitudinal_experiments.md`,
`nemotron_design_bank.md`, `tabular_pfn.md`, `tabular_pfn_experiments.md`,
`benchmarks.md`, `pfn_evaluation.md`, `prior_rounds.md`, `prior_rounds_challenger.md`,
`standalone_htr.md`, `sample_size_calculator.md`, and `design_notes/` (including
`heldout_benchmark_spec_2026-12-09.md`, `record_realism_targets_2026-12-11.md`, `pfn_sealed_preregistration_2026-12-09.md`, and
`prior_rounds_protocol.md`, `pfn_prior_optimizer_plan_2026-12-12.md`).

## Entry points

| Command | Code | Purpose |
|---|---|---|
| `python scripts/run_all_evidence.py` | `oci/inference/research_all_evidence_workflow.py` (`build_parser`, `main`) | Run, resume, or relaunch the all-evidence workflow (29 flags; everything else via `--set KEY=VALUE`) |
| `./run_synthetic.sh COHORT [OUT]` | `run_synthetic.sh`, `scripts/presets/{external,h100x8,rtxpro6000x8,dgx_station_gb300}.env` | Run a bundled synthetic cohort with a serving preset; `./run_synthetic.sh CONFIG.json` runs a configuration file's cohort with the preset's serving settings and the detected devices |
| `./run_benchmark.sh MACHINE BENCH` | `run_benchmark.sh`, `oci/evaluation/benchmark_driver.py`, `benchmarks/base_config.json` | The benchmark end to end on one machine (a preset name): LLM corpora the selected cells need (source expansion with the saved DGP; S5/S6 corpora) on a vLLM pool it starts and stops, `materialize`, `configs`, each run through `run_synthetic.sh CONFIG`, `aggregate`; resumes on rerun; `--plan` prints the plan and status; `--llm-url URLS` uses running vLLM servers for every LLM role in place of the preset's managed ones |
| `oci-evaluate-stage1` | `oci/evaluation/stage1.py` | Oracle-safe evaluation of frozen Stage 1 architectures; writes `OUT/evaluation/stage1/` |
| `oci-evaluate-attribution` | `oci/evaluation/attribution.py` | Credit Stage 2 variables to the Stage 1 architectures that supported them (any-source and sole-source); `--oracle` adds recovery by held-out R² |
| `python scripts/ablate_stage1_architectures.py` | `oci/evaluation/ablation.py` | `prepare`: leave-one-architecture-out handoffs and `run_stage2_from_artifacts.py` configs (never launches LLM jobs); `compare`: finished ablations versus the full run |
| `python scripts/benchmark.py` | `oci/evaluation/benchmark.py`, `oci/evaluation/benchmark_ceiling.py`, `benchmarks/{scenarios,seeds}.json` | `materialize`: one cohort per scenario, size, and seed (re-equation through `synthetic_data.reequation`, or the generator commands for S5/S6); `configs`: one workflow configuration per cell (never launches runs; confirmatory seeds need `--confirmatory` and are logged in `benchmarks/confirmatory_ledger.jsonl`); `aggregate`: finished runs versus oracle truth, with an oracle-covariate ceiling through Stage 2's `estimate_outer_fold` |
| `python scripts/run_stage2_from_artifacts.py` | same name | Stage 2 in a separate directory from a preserved handoff and split file (external endpoints only; for a dated-notes run, `dataset` is its `input/analysis_cohort.parquet`) |
| `python scripts/run_standalone_htr.py` | `oci/inference/standalone_htr.py` | `run`: HTR-only treatment effects per outer fold (no LLM, handoff, or Stage 2); `two_stage` (default) runs Stage 1's `MultiModelForestStage1HTRProvider` (cross-fitted HTR nuisance networks, then HTR effect networks; DINA for binary outcomes, against HTR propensity and per-arm outcome nuisances by default, from one three-head network or, with `run.nuisance_networks=separate`, one single-head network each, or Stage 1's bag-of-words ones with `--dina-nuisances bow`; as in Stage 1, every network starts from one masked-LM pretraining of the chunk encoder per outer fold) with one Stage 1 checkpoint unit per inner network, `joint` one network with e, m, and tau heads (tau by the pseudo-outcome on its own detached nuisances); cross-fitted held-out predictions and an oracle-free summary; resumable; `--devices` and `--jobs-per-device` run outer folds in parallel; `evaluate`: oracle comparison after the prediction hash verifies |
| `oci run`, `oci init` | `oci/cli.py`, `oci/experiments/runner.py`, `oci/inference/applied.py` | Standalone explicit-feature workflows |
| `python -m synthetic_data.cli` | `synthetic_data/` (`generator.py`, `generation_factors.py`, `dgp_terms.py`) | Synthetic cohort generator: confounder, effect-modifier, instrument, and prognostic roles; generation-time factors (covariate correlation, MCAR/MNAR documentation, post-treatment dated notes, proxies) |
| `python -m synthetic_data.cli reequation` | `synthetic_data/reequation.py` (`reequation_cohort`) | Recompute treatment and outcome over an existing synthetic cohort's true characteristics for a scenario (no LLM; text copied unchanged; refuses cohorts with post-treatment notes) |
| `python -m synthetic_data.cli rich-records` | `synthetic_data/rich_records/` (`contract.py`, `vocab.py`, `cohorts.py`, `simulate.py`, `compose.py`, `prompts.py`, `qc.py`, `writer.py`, `record.py`, `documented.py`, `stats.py`, `corpus.py`, `cli.py`) | Long multi-note training records under the record realism contract (`docs/design_notes/record_realism_targets_2026-12-11.md`), implemented independently of `heldout_bench` (never imports or reads it): `plan` (simulated profile per note type against the contract, no writer), `generate` (one cohort per training-split design-bank question with 8 disease-feature columns `{question_id}.{finding}`, of `--patients-per-cohort` patients or of sizes geometrically spaced over `--cohort-size-range` (or given by `--cohort-sizes`), larger cohorts extending smaller ones with the same patients; event timeline with telephone/portal, nursing, social-work, emergency, inpatient, and report notes; narrative, copied, and imported sections; `<<<key>>>`-delimited writer output from prefix-stable requests; 19 deterministic QC checks with repairs and restarts (the code-built checks, study terms included, run before any request and stop generation on a failure); OpenAI-compatible writer over several `--base-url`s with a guard accepting only gpt-oss, Nemotron, or Qwen, and a writer length calibration `--narrative-length-scale`, with per-note-type `--narrative-length-scale-type TYPE=SCALE` (requested narrative words only); SHA-256-keyed response cache, one append-only file per shard (`cache/shards/{cohort}/part-NNNNN.jsonl`, the per-request layout of earlier runs still read); `--fake-writer`; resumable shards; writes `rich_records_v1`: records in the row schema, a documented table under the contract's 70 column names, latent truth under `oracle/`, and a manifest with the contract's measurement statistics and drop rule, written only when QC dropped at most 10% of each cohort's patients, else `drop_report.json`), `report` |
| `python -m synthetic_data.cli longitudinal` | `synthetic_data/` (`longitudinal.py`, `longitudinal_history.py`, `designed_history.py`, `paraphrase_bank.py`, `pro_ctcae.py`, `study_designs.py`, `nemotron_bank.py`) | Generate five-modality longitudinal oncology cohorts (`notes`, `labs`, `encounters`, `vitals`, `pros`) with calibrated study-specific causal mechanisms (offline, paraphrase-sidecar, or realistic full-LLM notes; bundled 5,000-design Nemotron bank in `synthetic_data/designs/nemotron_5000.json.gz`, plus `design-bank` and `paraphrase-bank` authoring) |
| `python -m oci.longitudinal.cli` | `oci/longitudinal/` (`events.py`, `model.py`, `training.py`, `adapt.py`, `cli.py`, `tinyoncbert.py`) | `train`, `resume`, `evaluate`, `predict` (zero-shot), and `adapt-predict` (K-fold cross-fitted episodic factual adaptation with frozen CATE/calibration heads and automatic zero-shot safety gate) for the cross-modal longitudinal patient encoder and hybrid differentiable in-context R-learner + residual two-way CausalPFN study model (TinyBERT default note encoder or distilled `TinyOncBERT`, multi-query token attention + max + mean pooling, 32-token overlapping lossless windowing, optional per-slot longitudinal note temporal pooling `--per-slot-note-temporal`, optional study-adaptive lexical SVD `--lexical-dim`, study-adaptive sentence-concept MaxSim `--sentence-concept-dim`, and 2D block-weighted Ridge `--block-ridge`, configurable `--ridge-grid-size`, log-uniform context sampling `--context-size-sampling` & `--eval-context-size`, explicit per-modality longitudinal slope summaries, open-vocabulary lab/PRO/encounter inputs, sinh-warped logit histogram outcome head, direct CATE loss, propensity head, observational LOO-CV Ridge baseline, partial-grad/frozen backbone scaling + CPU prefetching up to N=10,000, and real-EHR-compatible prediction outputs) |
| `python -m oci.longitudinal.rich_cache` | `oci/longitudinal/` (`rich_cache.py`, `note_types.py`, `multimodal_pfn.py`, `multimodal_pfn_presets.py`), `benchmarks/pfn_tiers.json` (`rich_records`) | Stage-3 Stream C: `prepare --corpus DIR --output-dir NEW_DIR` encodes a `rich_records_v1` corpus once with frozen TinyOncBERT under a feature preset (default `multimodal_presence_chunks64_rich_2026-12-11`: every 64-token chunk up to 2,048 per patient, the 15-type contract note vocabulary, the chunk stream) into memory-mapped arrays (format `rich_records_cache_v2`; other formats refused with the rebuild command) with per-note provenance (chunks, mentions, per-note 1-2gram counts, structured event days), a key of each chunk's text and each mention's `[MASK]` anchor, each patient's structured events (labs, vitals, PROs, encounters) as JSON, the documented table (70 contract columns and 8 disease slots), each patient's kept and total units (fails closed unless 90% of a split's patients keep 95%), the last-note-to-index gaps, and the backbone SHA-256; cohorts split into `train` and `monitor` (`--monitor-fraction` by question-ID hash, or `--monitor-cohorts`); never opens `oracle/` or a latent-truth column; `report`. `multimodal_pfn train --rich-cache-dir DIR --rich-prob P` (needs `--prior-library`) adds Stream-C episodes: one cohort or one cancer (chosen among those holding the request, else the largest, capped at its size) or the split; library grammar or named programs bound to the documented columns, or the library's `stream_c.record_programs` (`stream_c.record_program_prob`; drawn only when all their columns are usable in the episode, else a bound tabular program); note thinning in a fraction `--rich-note-presence-prob` of episodes that rebuilds every note channel and keeps note-derived columns out of the mechanism; SentKM and NumKM concepts fitted once per distinct context text and anchor, as the live featurizer fits them; `notes_only`, `longitudinal` (the temporal encoder also reads the structured events), or `documented` observation; monitor on `rich_records` selection seeds (at most the tier's `max_studies`); `--v23-note-day-shift` moves Stream-A notes back by the cache's gaps; `--note-chunk-pooling` and `--note-type-embedding` (zero-initialized) pool each note's chunks and embed its type; large contexts: `--host-note-stream` (Stream-A/C note streams on the host, moved to the device one temporal-encoder block at a time), `--encoder-grad-patients K` (training passes with more than K context patients encode seeded blocks covering K of them with gradients, the rest without; queries always with), `--simulated-max-context` (Stream-B cap), `--eval-large-context-size`/`--eval-large-studies` (a monitor at that context on Stream C, else Stream A, logged as `eval_large_*`); the round-1 preset trains Streams A and C and tabular replay at contexts up to 20,000 and Stream B up to 5,000 |
| `python -m oci.tabular_pfn.cli` | `oci/tabular_pfn/` (`prior.py`, `program_prior.py`, `preprocessing.py`, `model.py`, `training.py`, `presets.py`, `cli.py`), `scripts/train_sparse_tabular_causal_pfn_2026-12-09.sh` | High-dimensional sparse tabular causal foundation model (`SparseTabularCausalPFN`) for Stage-2 / all-evidence candidate tables from one column up to `P = 3,500+` features and `N = 10,000+` patients, pretrained on a de-aliased 8-family causal mixture prior (`sparse_oci`, `reequation_calc`, `nemotron_design`, `tree_subgroup`, `causal_scm`, `interacting_clinical`, `universal_nonparametric`, and `informative_presence_ehr` covering exhaustive MCAR + informative presence/burstiness/dropout/access-collider patterns across 1–5 modality blocks including single-modality PRO-only tables with nonlinear and interacting $T$/$Y_0$/$\tau$ equations; with `presence_modality_blocks` (`--presence-modality-blocks`, on in the `SparseTabularCausalPFN_2026-12-09` preset) the sampled blocks decide which columns exist and presence/count columns are never masked): $O(N \cdot P)$ observational column statistics, $O(P)$ DeepSets role encoder + Round-1 top-$K$ pairwise-complete co-observed correlation-biased column attention + decoupled 4-channel + symmetric pairwise ARD LOO-CV Ridge nuisances (`X, X^2, tanh, M_c, X_a X_b`), Round-2 all-$P$ adjusted Robinson + confounder-modulated $O(8 N P)$ interaction scan + exact tiled all-pairs Robinson epistasis scan + pairwise ARD R-learner, residual two-way TabPFN attention (auto gradient-checkpointed above `N=1,200`) + 129-bin sinh posterior head, `--cv-folds` out-of-fold scoring, Normalized Saerens EM role calibration, and `.csv`/`.json` `--role-report` + `--print-roles` summaries; exact fp64 LOO ridges (`--loo-mode exact`, `--loo-max-leverage 0.98`) and binary squared-channel zeroing (`--zero-x2-binary`; checkpoints with a fix are format 2), the program-library prior (`--prior-library PATH`, `PriorConfig.library_path`: a frozen `prior_library_v1` file mixing simplicity-weighted `causal_programs` grammar programs, named programs, and the legacy families as `legacy:<family>` macros, with noise-column padding so P ranges from 1 to 3,500, an optional hash-checked `plugins` list of operator-plugin directories registered in every loading process, and an optional `stream_c` section of record programs that only Stage-3 Stream C draws; its file SHA-256 is recorded and pinned on resume; `metrics.jsonl` adds `by_family/` and `by_p/` keys and an `eval_smallp_*` monitor), small-P settings (`--small-p-fixes`, `small_p_em_min_features`; `TabularPreprocessor.for_model_config` turns on `keep_presence_only_columns` and `drop_reference_level` for such checkpoints), warm starts (`--init-from RUN_DIR_OR_CHECKPOINT`: source weights, the new run's config, shape check, source SHA-256 recorded), a large-context monitor (`--eval-large-context-size`, `--eval-large-studies`; `eval_large_*` keys on `selection` seeds 384 onward), risk-difference-scale null-heterogeneity monitor keys (`rd_*`, as `cate_metrics` defines null) beside the structural `is_null_hte` ones, `train --preset` (`SparseTabularCausalPFN_2026-12-09`, `SparseTabularCausalPFN_programs_round01` (contexts 80 to 20,000), archived `SparseTabularCausalPFN_2026-12-08`, `SparseTabularCausalPFN_2026-11-29`; `preset_sha256` omits fields added later while they hold their defaults) with `RUN_DIR/train_args.json`, evaluating the final `checkpoint.pt` directly |
| `python -m oci.evaluation.sealed` | `oci/evaluation/` (`sealed.py`, `sealed_report.py`, `sealed_methods.py`, `sealed_featurizers.py`, `sealed_fm_methods.py`, `sealed_ceiling.py`, `heldout_data.py`, `cate_metrics.py`, `cate_baselines.py`, `pfn_inference.py`, `tiers.py`), `benchmarks/{baseline_hparams,baseline_hparams_explicit,baseline_tuning_v1,baseline_tuning_v2,pfn_tiers,sealed_methods_2026-12-09,sealed_ceiling_documented_2026-12-09,sealed_ceiling_engineered_2026-12-09}.json`, `benchmarks/sealed_ledger.jsonl`, `scripts/tune_cate_baselines.py` | Single-run (`sealed_2026-12-09`) foundation-model evaluation on `heldout_2026-12-09` exports: `run`/`predict`/`seal` (predict on input files only, freeze and hash per-cohort predictions, verify, close the reader, then load the oracle and score with equal cohort weights and two-stage cluster-bootstrap intervals over patient worlds, a `longitudinal` corpus and its derived `notes_only`, `longitudinal_no_pros`, and `pros_only` corpora (`corpus.json` `derived_from`) forming one cluster); the methods file (schema `oci_sealed_methods_v1`) lists `baselines` suites (context-only preprocessing `context_preprocessor_v2`, whose missingness indicators do not depend on observed-value variance, recorded in each suite's identity; `baselines_text_stream` on `TextStreamFeaturizer` `text_stream_v2`, `baselines_explicit_multimodal` on `ExplicitMultimodalFeaturizer` `multimodal_presence_2026-12-09` with the five forest and gradient-boosting baselines of `baseline_tuning_v2.json`'s `explicit_multimodal` suite, whose `causal_forest_explicit` is the primary comparator; settings files carry a `status`, `interim_untuned` in the bundled files and `validation_tuned` from `scripts/tune_cate_baselines.py`) and `python` factories (`sparse_tabular_causal_pfn` and `multimodal_tabular_pfn`, both evaluating final `checkpoint.pt` with per-patient TinyOncBERT encodings cached per corpus in host memory (the note stream stays on the host for the temporal encoder's blocks) and cross-fitted AIPW intervals); Holm-adjusted primary endpoints `P1` (`pooled_het_skill` > 0), `P2` (vs `causal_forest_explicit`), and `P4` (vs `reference:zero`), plus mechanism-family subgroups (`V`, `S`, `L`, `E1`, `E2`, `P1_burst`, `P2_dropout`, `P3_cross`), 4 generator slices, and SES-barrier equity strata (`equity_ses_low`: `ses_barrier_score == 0`, `equity_ses_high`: `ses_barrier_score >= 2`); the test tier refuses to seal unless `--n-boot` is the pre-registered 10,000 and the pre-registration's Part B JSON block (`oci_preregistration_part_b_v1`, `parse_part_b`) is complete and matches the scored checkpoints, both settings files (which must be `validation_tuned`), the validation manifest, and `heldout_bench/FREEZE.json` (carried by every test arm's manifest), prints counts and hashes only, writes metrics (with `n_boot` and every oracle file's hash, `world.parquet` included) under `$OCI_HELDOUT_ORACLE_ROOT/sealed_results/`, and logs once to the ledger; `status`; `unseal` (refuses when the pre-registration no longer matches the ledger's SHA-256 or `--n-boot` differs from the recorded value); `ceiling` (`sealed_ceiling.py`, `benchmarks/sealed_ceiling_{documented,engineered}_2026-12-09.json`: test tier only after `unseal`). Run kinds come from a registry (`oci.rounds` adds `prior_round_NN_test` and `prior_reserve_round_NN` with their own readers, truth loaders, and Part B schema); `HeldoutInputReader` leaves program draws out unless a caller names their prefix (`include_prefixes`); the FM factories pass missingness masks to the model. The prior rounds supersede the single run's test tier: the designed `test_iid`/`test_shift` draws are scored only inside the rounds' reserve |
| `python -m heldout_bench.cli` | `heldout_bench/` (`registry.py`, `contexts.py`, `world.py`, `modalities.py`, `mechanisms.py`, `projection.py`, `scaffold.py`, `prompts.py`, `qc.py`, `render.py`, `transport.py`, `writer_guard.py`, `export.py`, `schema.py`) | Independent held-out cohort generator (`docs/design_notes/heldout_benchmark_spec_2026-12-09.md`): `generate` (resumable; event-driven records under the `record_realism_v1` contract (`docs/design_notes/record_realism_targets_2026-12-11.md`): one note per note-bearing encounter, telephone, portal, nursing, and social-work notes included, about 35 notes and 12,000 words per patient at the median, each a list of narrative, copied-forward, and imported sections; renders the `longitudinal` corpora's narrative sections (one `[[Section]]`-delimited request per note, prefix-stable per patient, QC on the narrative) with any note writer the guard accepts, an OpenAI-compatible server (`--writer openai`, default: `--temperature`, `--top-p`, `--request-extra`, `--skip-reasoning`) or a Claude endpoint of the Databricks AI Gateway (`--writer databricks`), with `--max-repairs`, `--max-restarts`, a writer length calibration `--narrative-length-scale` with per-note-type `--narrative-length-scale-type TYPE=SCALE` (requested narrative words only), and `--allow-other-writer`; then deterministically derives zero-extra-LLM-cost `notes_only` (the same notes, its table what the notes state), `longitudinal_no_pros`, and `pros_only` corpora; pilot, validation, `test_iid`, `test_shift` arms; corpora of different sizes (context pools geometric 2,000–20,000 across each arm's corpora, dealt so every context spans small to large; cohorts are the grid sizes 100–10,000 below a corpus's pool plus the whole pool; `export.max_blocks` bounds the blocks rendered); 4th latent `latent_access` + documented SES barriers + burden- and SES-driven cadence + daily inpatient bursts + informative/MCAR PRO dropout + nonlinear/interacting `E1`/`E2`/`P1_burst`/`P2_dropout`/`P2_pro_only`/`P3_cross` primary mechanisms; QC with repair and drop; SHA-256 request cache), `finalize` (arm manifest with each corpus's drop fraction; refuses an arm where QC dropped more than 10% of a corpus), `verify` (also refuses it), `report`, `freeze` (`heldout_bench/FREEZE.json`), `layout` (per-corpus pools, query rows, and cohort sizes; counts only), `schema` (`program_schema.py`: the documented columns a record causal program may read, per generator and context, `--json` or `--markdown`), `add-draws` (`program_draws.py`: program-mechanism draws `{prefix}{program_sha256[:12]}_d{k:02d}` with `"draw_source": "program"` on rendered corpora at no LLM cost, oracles under the sealed root for test arms, cohorts kept only when each context arm has at least two patients and both outcome values, idempotent, counts and hashes only; `--coverage PATH` writes per-program compatible-corpus and draw counts) |
| `python -m causal_programs` | `causal_programs/` (`schema.py`, `numeric.py`, `expr.py`, `covariates.py`, `program.py`, `grammar.py`, `plugins.py`, `binding.py`, `catalog.py`, `examples/`) | Numpy-only language for causal data-generating programs (`causal_program_v1`; `tabular` programs generate covariates, `record` programs read documented columns of existing patient records): `catalog` (the language reference), `validate FILE [--observed-columns] [--plugins]`, `dl FILE --grammar G` (exact description length under a `causal_grammar_v1` hierarchical simplicity-weighted grammar, a value off a grid but within its range scored at the nearest grid value; `mechanism_description_length` for record programs, with optional `column_levels`); `simulate`, `simulate_on_records`, `bind_to_records`, canonical SHA-256; plugins pass an AST allowlist (`check_plugin_source`: no `_` attributes, `__` strings, or `format`) unless `trusted=True`, and the same file bytes register once per process (reference-counted `load_plugins`/`unload_plugins`) |
| `python -m oci.rounds` | `oci/rounds/` (`config.py`, `state.py`, `heldout.py`, `tabular.py`, `methods.py`, `evaluation.py`, `prereg.py`, `provenance.py`, `report.py`, `profile.py`, `optimizer.py`, `barriers.py`, `cli.py`), `benchmarks/prior_rounds/{program.json,baseline_hparams_raw_x{,_round_NN}.json,baseline_hparams_text_stream.json,baseline_hparams_explicit.json,baseline_tuning_rounds_2026-12-11.json,library/,burned/,agents/}`, `benchmarks/rounds_ledger.jsonl`, `scripts/train_programs_round.sh` (`MM_INIT_HEAD`), `.claude/skills/prior-rounds/` | Prior rounds (`docs/prior_rounds.md`, protocol `docs/design_notes/prior_rounds_protocol.md`): `status`; `library check|freeze --round N`; `library reset --round N --confirm-reset` (discards an unused freeze: refused once anything of the round besides freezes and resets remains in the ledger, a later library is frozen, or, for the latest frozen round, the reserve has a pool; the sealed novelty thresholds move to `discarded/library_reset_KK/` and the reset-aware ledger ignores the earlier `library_frozen`); `library profile --round N [--library [LABEL=]PATH ...] [--against M] [--seed-set exploration|confirmation:K] [--rich-cache-dir DIR]` (`profile.py`: what a library's training draws contain under the round's preset or a labelled non-definitive fallback: structure of grammar draws, effective inputs by permutation with frozen sample statistics, realized risk-difference classes, repetition after consistent renaming, confounding bias, whole-library P and behavior at the preset's context sizes, Stream B binding, and Stream C binding, record-program share, and effective inputs on the multimodal preset's rich cache (notes thinned at the preset's `rich_note_presence_prob`, record-path fallbacks reported; manifest SHA-256 recorded; missing, with a reason, without the cache), with intervals; private JSON and Markdown under `artifacts/prior_rounds/library_profiles/round_NN/`, reused while current and reported by `library check` as current, stale, or missing; from round 2, `library freeze` refuses a library without a current, complete profile (every layer, Stream C on the preset's own rich cache when the preset trains on it (`rich_prob > 0`), the round's own tabular preset, the policy's standard settings, the current update policy's SHA-256) and a comparison against round N−1's frozen library that does not reject it; `--against` scores candidates by the designer-only `benchmarks/prior_rounds/update_policy.json`, `oci_prior_update_policy_v1`, provisional and protected from designer patches; the console prints aggregates and hashes only); `library optimize --round N [--jobs J] [--verify] [--fresh]` (`optimizer.py`, from the policy's `optimizer.applies_from_round`, round 2: the routine update as code, no LLM choosing parameters or the winner; the trusted side checks that round N−1 is frozen, unsealed, and folded and exports a hashed input bundle (round N−1's library, the policy, the folded programs and plugins, the typed test feedback `oci_prior_feedback_v1`, optional probe results `artifacts/prior_rounds/probes/round_NN.json`, presets, the rich cache's documented columns) to `python -m oci.rounds.optimizer`, a subprocess without `OCI_HELDOUT_ORACLE_ROOT` or `OCI_ROUNDS_WORKSPACE` that never imports the ledger, sealed, or held-out modules: a replay control (the named group at `replay.total_mass`, folded record programs only in `stream_c`, every folded spec given a disposition), at most two supported weaknesses or a coverage round, step goals, a bounded seeded search over the policy's parameter groups (factors applied to round N−1's values; probability vectors renormalized once over entries outside `hold_fixed`; base paths every regime overrides skipped; proposals deduplicated by sampling law; reduced screens that keep any layer a searched goal needs; full exploration profiles), finalists locked before confirmation, and a finalist adopted only when it passes every per-set check on every confirmation set, its mean gain reaches the required gain (the smaller of `min_gain` and the smallest step's achievable gain), and, in feedback mode, each selected event's improvement has a pooled Newcombe lower bound above zero; folded specs need primary cells and may use only their own plugin's operators and round N−1's (each plugin registered per spec and released after; collisions excluded); carried record programs are rechecked against the documented columns; private outputs, `decision.json` (the same for any job count, with a review list for the designer) and a proposal library, Markdown, and patch, under `artifacts/prior_rounds/library_candidates/round_NN/`; `--verify` recomputes it read-only, also after the freeze; from that round `library freeze` needs the decision to verify against the committed library and be freeze-ready, or an `override.json` (`oci_prior_optimizer_override_v1`), and `library_frozen` records `optimizer: decision|override`); `heldout submit|remaining|close|reset` (primary-cell programs only, and record programs only when some record type of each arm they are drawn on documents all their required columns together, others refused uncounted; novelty by DL under the frozen library grammar at the `novelty.dl_quantile` percentile, values off a grid but within its range scored at the nearest grid value, out-of-support programs of both kinds accepted, record-program level reads only on documented categorical columns, below their level counts, and categorical columns only by level; accepted specs sealed at once; keyed val/test split at close; `reset --confirm-reset` discards an unscored pool to `discarded/` in the sealed root and the reset-aware ledger restarts its cap); `generate --round N --split val|test [--part]` (tabular cohorts from tabular programs, and record cohorts from record programs (`kind: "record"`, submitted with `--kind record`), which assign treatment and outcome to rendered heldout_bench records through `heldout_bench.cli add-draws`, with a per-program coverage record, which completeness requires to be current and to account for every draw; `--part heldout` may run again while a program had no compatible corpus or the record is stale); `register` (only checkpoints trained on the frozen round library; the raw-X suite on round N's `baseline_hparams_raw_x_round_NN.json`, heldout baseline suites on the rounds' own settings files `benchmarks/prior_rounds/baseline_hparams_{text_stream,explicit}.json`); `evaluate` (visible val, interim baseline settings allowed with a note, the interim `baseline_hparams_raw_x.json` until round N's file exists); `prereg` (Part B `oci_prior_round_part_b_v1`, with `primary_interval: "program_level"`, the splits' completeness counts, and each baseline-settings file's status and unsplittable `baseline:stage:nN` cells, the latter only noted, and `baseline_provenance`: each settings file's `oci_baseline_provenance_v1` record in `benchmarks/prior_rounds/baseline_provenance/` (`raw_x_round_NN.json`, `text_stream.json`, `explicit_multimodal.json`, written by `scripts/tune_cate_baselines.py` beside the selected file), verified against the grid and settings SHA-256s and, for raw-X, round N's val tabular manifest, for the heldout suites, the validation arm's scheduled designed draws); `seal-run --split test|reserve` (through the sealed evaluator; `evaluate`, `prereg`, and `seal-run` refuse a split whose generated cohorts do not account for every assigned spec, `heldout.split_completeness`; `prereg` and `seal-run` refuse baseline-settings files that are not `validation_tuned`, which `scripts/tune_cate_baselines.py` writes from `benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json` (schema `oci_baseline_tuning_v3`: the raw-X suite on a round's visible val tabular cohorts with `--round N`, the heldout suites on the validation arm's designed draws; row-scaled leaf candidates, only candidates whose tree stages can split at every scored context size eligible)); `unseal --round N` or `--reserve --confirm-reserve-unseal`; `fold`; `reserve submit|remaining|close|generate|reset`; `report --audience user|designer|challenger` (every endpoint's primary interval, p-value, and Holm adjustment are program-level, resampling record programs, then worlds, and the cluster-bootstrap interval, conditional on the split's programs, is a secondary interval with its own Holm family; the user and unsealed reports add generator, arm, draw-source, mechanism-family, secondary-cell, and equity slices and the in-prior gap at the run's evaluation context size; aggregates by tag, DL, P, and context-size bucket (`n:5000` holds 5,000–9,999 rows) only for the agents; the designer's adds exploratory paired differences per group, current model minus the comparator forest and from round 2 minus the previous checkpoint, with program-level intervals, its test section the only input to the update rule, written also as the typed `round_NN_designer_feedback.json` once the test split is unsealed); `barrier selftest|run|apply|clean` (`barriers.py`: the `prior-designer`, `heldout-challenger`, and `reserve-author` roles as headless `claude -p` sessions with `--restricted --safe-mode`, `dontAsk` permissions, and no session persistence, never subagents; the challenger and reserve author in a clean room under `$OCI_ROUNDS_WORKSPACE` (default `/tmp/oci_rounds`) with read-only `inputs/` copies and one path-checked `./run` wrapper (`barrier exec`); the designer in a shallow local clone under Claude Code's bubblewrap sandbox, with the main checkout's Stream C caches linked read-only (their resolved targets denied to writes) and the main checkout's `library_candidates/` denied to reads, its changes returned as a patch for `barrier apply`; `selftest` probes every role against sentinels and decides from the recorded tool calls, and `run` needs a passing self-test under 24 hours old for the installed Claude Code version and barrier code). The `prior-rounds` skill orchestrates |
| `./run_sample_size_calculator.sh` | `sample_size_calculator/` (`app.py`, `population.py`, `orthogonal_tests.py`, `engine.R`, `run.R`, `binary_selection_methods.R`, `index.html`, `app.js`) | Modifier-selection sample-size calculator: a loopback web dashboard (`--port`, `--runs-dir`; runs in `artifacts/sample_size_calculator/`) or one run with `--config CONFIG.json --output NEW_DIR`; simulates binary-outcome studies from a tabular DGP and reports how often a selector meets sensitivity and false-positive-rate targets per sample size: `selector: "lasso"` (Gao DINA lasso for log OR, Zhao residual lasso for RD) or `"orthogonal_tests"` (Stage 2's `candidate_tests` and `combine_and_select` with Stage 2's defaults, BH at `modifier_q`); standard-library Python plus R (`glmnet`, `jsonlite`); the orthogonal tests need the OCI environment (`PYTHON=.venv/bin/python`) |

Helper scripts: `scripts/detect_all_evidence_hardware.py` (GPU and worker
sizing for `run_synthetic.sh`), `scripts/configure_local_cuda.py` (exposes
the `local-llm` CUDA toolkit inside `.venv` for vLLM), and
`scripts/profile_pfn_context_scaling.py` (`tabular` or `multimodal`: peak GPU
memory, seconds, and host memory of a round preset's training pass and
cross-fitted inference per context size up to 20,000, with a wall-time
projection; run on the training GPU before raising a context ceiling).

## Package map

```text
oci/
├── config.py                         # Stage 1 template and `oci run` dataclasses (ExperimentConfig)
├── cli.py                            # `oci init`, `oci run`
├── evaluation/stage1.py              # oci-evaluate-stage1 (scores the handed-off embedding directions)
├── evaluation/stage1_lexical_null.py # Random-chunk null for lexical recovery (--null-draws)
├── evaluation/stage1_timing_report.py  # Per-architecture Stage 1 wall time in the evaluation output
├── evaluation/attribution.py         # oci-evaluate-attribution (Stage 2 lineage, oracle recovery by R²)
├── evaluation/ablation.py            # scripts/ablate_stage1_architectures.py (prepare, compare)
├── evaluation/benchmark.py           # scripts/benchmark.py (registry, seed guard and ledger,
│                                     #   materialize, configs, aggregate metrics)
├── evaluation/benchmark_ceiling.py   # Oracle-covariate ceiling via estimate_outer_fold
├── evaluation/benchmark_driver.py    # run_benchmark.sh: generation, materialize, configs, runs, aggregate
├── evaluation/cate_metrics.py        # Per-cohort CATE metrics, equal-weight aggregation, cluster and program-level bootstrap, Holm
├── evaluation/cate_baselines.py      # Classical CATE baselines (arm mean, AIPW, T/R/DR learners, causal forest),
│                                     #   context_preprocessor_v2, split feasibility per context size
├── evaluation/pfn_inference.py       # Cross-fitted PFN nuisances, AIPW ATE interval, BLP
├── evaluation/tiers.py               # Seed tiers (benchmarks/pfn_tiers.json, prior-round seeds; training streams tabular_prior,
│                                     #   mmai_v23, rich_records), design split, SEALED guard
├── evaluation/heldout_data.py        # heldout_bench export reader (allow-listed inputs; oracle after freeze)
├── evaluation/sealed.py              # python -m oci.evaluation.sealed (run-kind registry, predict, freeze, score, ledger, unseal)
├── evaluation/sealed_report.py       # Sealed-run summaries, primary endpoints, unsealed report
├── evaluation/sealed_methods.py      # Methods-file adapters (baselines suites, python factories)
├── evaluation/sealed_featurizers.py  # Label-free text and structured-modality featurizer for the baselines
├── evaluation/sealed_fm_methods.py   # Sealed adapters for SparseTabularCausalPFN & MultimodalTabularPFN; ExplicitMultimodalFeaturizer
├── evaluation/sealed_ceiling.py      # Oracle-covariate ceilings (documented, engineered): reader, featurizer, methods, comparison
├── extraction/                       # `oci run` extraction: explicit_features, complete_paged,
│                                     #   contract_lexical_context, llm_routing, cache
├── models/
│   ├── causal_forest_head.py         # CausalForestDML wrapper with elastic-net nuisances
│   ├── elastic_net_nuisance.py       # Clone-safe elastic-net nuisance estimators and fit audits
│   ├── super_learner_nuisance.py     # Stacked nuisance learner (elastic net, boosting, forest)
│   ├── dina.py                       # Gao–Hastie Bernoulli DINA objectives
│   ├── hierarchical_transformer_extractor.py   # HTR model
│   ├── htr_number_summary.py         # Per-chunk number summaries for HTR (template default)
│   ├── concept_embedding_cache.py    # Chunk embedding cache (Stage 1)
│   └── explicit_feature_featurizer.py          # `oci run` featurization
├── longitudinal/
│   ├── events.py                     # Five-modality real-EHR/simulator featurization + 64-d presence/burstiness + note cadence + sentence extraction
│   ├── model.py                      # Cross-modal PatientEncoder + CrossModalTimeline (3-d/4-d clock) + CausalStudyModel
│   ├── training.py                   # Episode simulation, mixed-precision/grad-accum training, baselines
│   ├── adapt.py                      # K-fold cross-fitted episodic factual adaptation with zero-shot safety gate
│   ├── tinyoncbert.py                # Compact 22.7M oncology sentence encoder distilled from Qwen3-Embedding-0.6B
│   ├── multimodal_pfn.py             # Stage-3 MultimodalTabularPFN & ExplicitMultimodalFeaturizer (`python -m oci.longitudinal.multimodal_pfn`)
│   ├── note_chunks.py                # Clause-aware token-budget note chunks (`note_chunk_tokens`, 64 in the
│   │                                 #   rounds' `multimodal_presence_chunks64_rich_2026-12-11`); lossless windowed encoders
│   ├── multimodal_pfn_presets.py     # Named Stage-3 recipes (MultimodalTabularPFN_2026-12-09, _programs_round01 on long
│   │                                 #   records with Streams A, B, C and tabular replay, contexts up to 20,000, archived
│   │                                 #   _programs_round01_v23chunks64_2026-12-10 and 2026-12-03)
│   ├── note_types.py                 # 15-type note vocabulary (contract_2026-12-11) from rich-records and heldout_bench
│   │                                 #   titles and v23 event types (heldout constants copied); 38-d rich note timeline;
│   │                                 #   [Day N] header stripping (rich preset)
│   ├── rich_cache.py                 # Stream C: rich_records_v1 cache (`prepare`, `report`; per-note provenance, never
│   │                                 #   reads oracle/) and RichRecordsEpisodeStore episodes with library mechanisms
│   ├── mmai_v23.py                   # Stream-A long-note episodes (independent unmeasured conf sign, 26-d cadence; note
│   │                                 #   thinning needs a format-3 cache and rebuilds every note channel but the lexical ones)
│   │                                 #   `prepare --note-chunk-tokens 64` builds the rounds' chunked cache; optional
│   │                                 #   chunk stream, 15-type timeline, and note-day shift from rich-corpus gaps
│   └── cli.py                        # `python -m oci.longitudinal.cli` (train, resume, evaluate, predict, adapt-predict)
├── tabular_pfn/
│   ├── prior.py                      # De-aliased 8-family causal prior (sparse_oci..universal_nonparametric + informative_presence_ehr)
│   ├── program_prior.py              # Program-library prior (prior_library_v1): grammar programs, named programs, legacy macros;
│   │                                 #   `stream_c` record programs (Stage-3 Stream C only)
│   ├── preprocessing.py              # Context-only mixed-type + 3-state EHR missingness preprocessor
│   ├── model.py                      # SparseTabularCausalPFN (2-round pairwise ARD R-learner + TabPFN) + Saerens EM role calibration
│   ├── training.py                   # Async-prefetched training, resume, warm-start (--init-from), and 8-family held-out evaluation
│   ├── presets.py                    # Named training recipes (SparseTabularCausalPFN_2026-12-09, _programs_round01 to 20,000 rows, archived 2026-12-08, 2026-11-29)
│   └── cli.py                        # `python -m oci.tabular_pfn.cli` (train, resume, evaluate, predict + CSV/JSON role reports)
├── rounds/                           # python -m oci.rounds: library freeze, held-out submit/close, generate,
│                                     #   register, evaluate, prereg, seal-run, unseal, fold, reserve, report,
│                                     #   barrier (clean-room Claude Code sessions for the barrier roles),
│                                     #   library profile (profile.py), baseline tuning provenance (provenance.py),
│                                     #   library optimize (optimizer.py: deterministic update from round 2)
├── utils/calibration.py              # Platt calibration of nuisance predictions
└── inference/
    │ # Workflow and Stage 1
    ├── research_all_evidence_workflow.py   # Components, config compilation, resume, reselection
    ├── pretreatment_notes.py         # Optional dated-notes input (`notes`): builds and verifies
    │                                 #   input/analysis_cohort.parquet, its manifest, and the audit
    ├── stage1_architectures.py       # Canonical registry and selector semantics
    ├── stage1_architecture_artifacts.py    # Per-architecture views for explicit selections
    ├── stage1_checkpointing.py       # Per-context Stage 1 checkpoints
    ├── stage1_timing.py              # Reporting-only section timer; components/*/timing.jsonl
    ├── multi_model_forest_stage1.py  # BoW, HTR, embedding, matched-pair text models per context
    ├── htr_trainer.py, htr_evidence_provider.py, stage1_dina.py
    ├── multi_model_pair_uplift.py    # matched_pair_uplift: caliper matching on e and mu0, BoW pair
    │                                 #   conditional logit (binary) / paired-difference elastic net
    ├── sparse_text_modeling.py, stage1_modeling_support.py   # Shared Stage 1 modeling primitives
    ├── embedding_contrast_discovery.py     # Embedding contrasts (whole-cohort, clustered, retrieval)
    ├── tfidf_topic_stage1.py, tfidf_topic_discovery.py, tfidf_topic_score_selection.py
    │                                 # TF-IDF topics and orphan n-grams; writes split_provenance.jsonl
    ├── neural_query_agentic_forest.py, neural_query_discovery_runtime.py, neural_cohort_witness.py
    │ # Stage 2
    ├── plain_handoff_stage2.py       # Stage 2 config, LLM transport, managed-pool orchestration,
    │                                 #   evidence interpretation, consolidation, definitions, run loop
    ├── plain_handoff_stage2_evidence.py    # Handoff → evidence cards (uses all_evidence_fusion.py)
    ├── plain_handoff_stage2_analysis.py    # Extraction, aggregate review and refinement, filters,
    │                                 #   selection driver, held-out extraction, final estimation
    ├── stage2_multi_model_config.py, stage2_elastic_net_selection.py   # Selection policy (config)
    ├── stage2_multi_model_selection.py     # Resampled evidence families, predictive nuisance selection
    ├── stage2_modifier_tests.py      # Orthogonal modifier tests, Cauchy combination, BH, labels
    ├── stage2_modifier_ranking.py, stage2_modifier_count.py   # Modifier selection (orthogonal_tests,
    │                                 #   or balanced_evidence ranking and budget/estimator choice)
    ├── stage2_nuisance_selection.py, stage2_statistical_selection.py, stage2_interaction_screen.py
    ├── stage2_effect_estimators.py, stage2_dina.py, stage2_final_modeling.py   # Final effect models
    ├── stage2_diagnostics.py         # Oracle-free BLP (primary test), GATES, CLAN, RATE, ATO,
    │                                 #   trimming, SMDs, CATE variance decomposition, outer-fold
    │                                 #   modifier confirmation (reporting only)
    ├── stage2_sensitivity.py         # Unmeasured-confounding sensitivity: E-values, OVB bounds,
    │                                 #   robustness values, per-fold benchmark refits (reporting only)
    ├── stage2_extraction_failures.py # Extraction-failure masks and reports
    ├── stage2_documented_unknown.py  # Reserved documented_unknown state: mapping rules, reports
    ├── nuisance_diagnostics.py       # Held-out nuisance diagnostics, overlap policy
    ├── stage2_estimand_ontology*.py, stage2_modifier_concepts.py, stage2_multi_model_adjudication.py,
    │   stage2_matched_batch.py, stage2_sequential_consolidation.py   # Optional extensions
    ├── stage2_sampling.py, stage2_endpoint_pool.py, stage2_concurrency.py, vllm_server_pool.py
    │                                 # Sampling profiles, extraction routing, live limits, managed vLLM
    ├── stage2_preflight.py           # Read-only Stage 2-only validation
    ├── stage2_variable_ontology.py   # Define-or-decompose and merge-and-harmonize validators,
    │                                 #   label crosswalks, exact-duplicate merging, dispositions
    ├── stage2_prompt_catalog.py, stage2_clinical_prompts.py, stage2_request_audit.py, ...
    ├── standalone_htr.py             # scripts/run_standalone_htr.py: HTR-only effects (Stage 1 two-stage or joint)
    ├── htr_mlm_pretraining.py        # Masked-LM pretraining of the HTR chunk encoder (Stage 1, per context)
    │ # `oci run`
    └── applied.py, applied_explicit_feature_forest.py, agentic_explicit_feature_forest.py,
        agentic_attention_variable_forest.py, multi_model_agentic_forest.py
```

`heldout_bench/` also sits beside `oci/` and is not in the wheel. It imports
only the standard library, numpy, scipy, pandas, pyarrow, scikit-learn, and
`causal_programs`, never `oci` or `synthetic_data`, and nothing in `oci/` or
`synthetic_data/` imports it (`oci.rounds` calls its CLI by subprocess) (`tests/test_heldout_bench.py` checks both directions, that its
copied schema constants still match `oci/longitudinal/events.py` and
`oci/evaluation/heldout_data.py`, and that the note types and titles copied into
`oci/longitudinal/note_types.py` still match `heldout_bench.scaffold`). Test-arm oracles, render caches, QC details,
and the test seed entropy live under `$OCI_HELDOUT_ORACLE_ROOT/heldout_2026-12-09/`;
test-arm input directories carry a `SEALED` marker.

`causal_programs/` sits beside `oci/` and is in the wheel. It imports only the
standard library and numpy, never `oci`, `synthetic_data`, or `heldout_bench`;
`oci`, `synthetic_data` (Stream-B library episodes take a program sampler or a
grammar, never `oci` code), and `heldout_bench` may import it
(`tests/test_heldout_bench.py` checks the boundary).

`.claude/skills/` is tracked (the rest of `.claude/` is git-ignored). The
barrier roles have no `.claude/agents/` definitions on purpose: they run only
through `python -m oci.rounds barrier run`, with their instructions in
`benchmarks/prior_rounds/agents/`. `.claude/settings.local.json` (which sets
`OCI_HELDOUT_ORACLE_ROOT` for the session) is git-ignored and created per
checkout. Prior rounds run from a Claude Code session started at the
repository root through the `prior-rounds` skill (`/prior-rounds`); its
preflight checks the sealed root and the `claude` CLI and runs `barrier
selftest`, and its "First round on a new setup" section gives the order
(`docs/prior_rounds.md`, "Running rounds with Claude Code"). `python -m heldout_bench.cli freeze` runs once,
committed, after `validation` and before the first test arm is generated.

`sample_size_calculator/` sits beside `oci/` and `synthetic_data/` but is not
in the wheel (`[tool.setuptools.packages.find]`). `app.py` and `population.py`
are standard-library only (3.9+) and never import `oci`; only
`orthogonal_tests.py` does, in a worker that `app.py` starts once per run with
its own interpreter when `selector` is `orthogonal_tests` (R sends it each
study over a loopback socket; `OCI_CALCULATOR_TESTS_PORT`). The lasso
selectors are R. `./run_sample_size_calculator.sh` runs `python3 -m
sample_size_calculator` with the repository root on `PYTHONPATH`. Each run
copies its sources into `RUN/sources/`, and R and the worker execute those
copies. Study seeds come from `engine.R`'s `study_seed` (1000 apart, 2500 per
size); `app.py` keeps `calibration_seed` outside them. The worker reads
`max_modifiers` and `categorical_min_count` from OCI's config classes but
copies `propensity_clip`, and `app.py` copies the default `q`;
`tests/test_sample_size_calculator.py` checks both copies against Stage 2, and
signature changes in `stage2_modifier_tests.py` must be reflected in
`orthogonal_tests.py`.

Stage 1 uses `htr_trainer.py` and `sparse_text_modeling.py` and never imports
the `oci run` agentic runners (`tests/test_import_boundaries.py` enforces
this). The dependency runs the other way: `AgenticAttentionVariableForestRunner`
subclasses `HTRTrainer`, so changes to `htr_trainer.py` affect both Stage 1 and
`oci run`. `HTRTrainer._dina_effect_nuisance` and `_dina_effect_predictions`
supply a DINA effect network's nuisances (Stage 1: bag-of-words, cross-fitted
inside each effect fold); `scripts/run_standalone_htr.py` overrides them. `stage2_role_adjudication.py` holds only prompt-bounding limits and
JSON helpers; roles come from statistical selection.

## Stage 1 architectures

The canonical order in `oci/inference/stage1_architectures.py` is:

1. `bow_nuisance`
2. `bow_r_loss`
3. `matched_pair_uplift`
4. `htr_neural`
5. `embedding_whole_cohort`
6. `embedding_clustered`
7. `tfidf_semantic_retrieval_contrasts`
8. `tfidf_topics`
9. `tfidf_orphan_ngrams`
10. `neural_query_moments`

When `science.stage1_architectures` (`--architectures`) is omitted, the
architectures enabled by the Stage 1 template's switches run: eight with the
bundled template (all except `tfidf_semantic_retrieval_contrasts`
and `tfidf_orphan_ngrams`), for binary and continuous outcomes. `all` selects
all ten. An explicit selection is recorded in
`stage1_architectures/manifest.json` and cannot change on resume. Private
prerequisites (for example BoW nuisance fits for embedding architectures) may
run, but only selected architectures enter the handoff.
Keep the omitted-selector path's behavior unchanged.

`bow_r_loss` cross-validates each penalized linear effect model's ridge penalty
over `multi_model_forest.bow_effect_ridge_alpha_grid` (the lowest pooled
held-out effect loss over the effect folds; `[]` restores each view's fixed
`ridge_alpha`), and its term-ranking fit uses the chosen value.
`htr_neural` pretrains the chunk encoder on the masked-language-model task once
per context, on the text of its training rows only, and every HTR nuisance and
effect network of the context starts from it (checkpoint unit
`htr/mlm_pretraining`; `agentic_attention_variable_forest.mlm_epochs`, 3 in the
template; `oci run` refuses it). The template also turns on per-chunk number
summaries (`htr_numeric_summary`). Both need the transformers backend.
Neural-query consensus groups are ordered by the median absolute held-out z of
their members (scored on inner partitions of the context's training rows,
never its held-out rows), then by the training score; the order sets query IDs
and never gates queries. Queries are fitted, scored, and retrieved only on
chunks with at least 12 letters or digits (`informative_chunk_text` in
`oci/models/concept_embedding_utils.py`, shared with embedding retrieval), and
each query keeps its 30 highest-contrast phrases (`evidence_ngram_top_k`),
contrasting the witness chunks of its 30 highest-ranked patients
(`evidence_ngram_top_patients`) with the other training patients' best chunks
while handing off only the top 10 patients' chunks (`evidence_top_patients`).
For evaluation only, each text-model context writes
its held-out rows' scores on the exact handed-off embedding directions
(`EMBEDDING_DIRECTION_SCORE_SOURCES` in `stage1_architecture_artifacts.py`).
Every Stage 1 component writes reporting-only wall time per architecture
(`components/*/timing.jsonl`, `stage1_timing.py`); timing never enters a
checkpoint identity or a fitted value.

## Stage 2

`multi_model` is the only selection mode and the default. Per outer fold:
evidence cards → interpretation → closed-format definitions (each exact-name
candidate group is defined as one variable or decomposed into 2 to 12, every
label with a meaning and the statements that establish it; no free-text type;
`04_define_or_decompose`, validated in `stage2_variable_ontology.py`; a group
still invalid after repairs is dropped) → harmonized merging in mixed batches
(`03_merge_and_harmonize`: one shared definition per group and a label
crosswalk mapping every member label; investigator-specified features are
locked members; at most `consolidation_max_response_repairs`, default 3,
repairs per batch) →
outer-training extraction with aggregate review and failure-driven definition
refinement (each cell is a value, not documented (null), the reserved
`documented_unknown`, or an extraction failure; every encoder keeps the three
non-value states as separate grouped indicators) → informativeness and
extraction-failure filter
(`min_informative_patients`, `max_extraction_failure_fraction`) → optional
estimand search → selection consolidation (post-extraction merging of
equivalent measurements; on by default for all-evidence runs through
`_selection_consolidation_mapping`, off for explicit-only and tabular) →
resampled evidence families and
predictive nuisance selection (under `orthogonal_tests` only the nuisance
models and the univariable treatment/outcome associations run; the effect-only
families are skipped) → modifier selection by `orthogonal_tests` (the
default: training-row final-estimation nuisances, whose inner-fold models are
stored in `selection/nuisance_models/` for reuse; `r_projection`,
`aipw_projection`, and `outcome_interaction` tests per candidate; Cauchy
combination; BH at `modifier_selection.q`) → held-out extraction of the full
nuisance-candidate catalog → final refit with nuisances from the configured
nuisance learner (super learner by default; raw out-of-fold predictions for
training rows; for held-out rows, the average of the inner-fold models, each
Platt-calibrated on its own inner-validation rows; the stored inner-fold models
score the held-out rows when their fingerprint verifies) of the
estimator ensemble (unweighted mean of `causal_forest`, `linear_interactions`,
and `dina` for binary outcomes; the interaction model leaves the selected
modifiers' interactions and main effects unpenalized, guarded by events per
parameter with a separation fallback) → cross-fitted predictions (with the
reporting-only `outside_overlap` flag), the co-primary clipped AIPW ATE and
overlap-weighted ATO (`stage2.lead_estimand` labels which leads) with their
reporting-only sensitivity to unmeasured confounding (E-values, omitted-variable-bias
bounds and robustness values, and per-fold elastic-net benchmark refits without each
of the top `stage2.sensitivity.benchmark_groups` discovered variables), and
`heterogeneity_diagnostics.json` (the pooled BLP `beta2` > 0 is the
pre-specified primary heterogeneity test; GATES and RATE are secondary),
including the reporting-only outer-fold confirmation of the selected modifiers
(the inferential result: held-out tests and effect sizes, cross-fold concept
matching with Meinshausen–Meier–Bühlmann aggregation; training-row modifier-test
p-values are screening values) and the CATE variance decomposition (prognosis
versus selected modifiers). No per-patient CATE interval is reported for the
ensemble.
`modifier_selection.rule:
"balanced_evidence"` instead runs the nested modifier ranking and
budget/estimator choice; concept review requires it. Details:
`docs/how_it_works.md` and `docs/stage2_selection.md`.

Configuration rules:

- Unknown keys under `stage2` are errors (`_reject_unknown_stage2_keys`), and
  so are unknown keys under `notes`.
- With `notes` (dated-notes input), every loader reads
  `input/analysis_cohort.parquet` (`ResearchStage1Config.analysis_dataset`, via
  `_load_analysis_dataset`), which the first Stage 1 start builds. Later starts
  verify the source hashes, the `notes` settings, and the derived file against
  `input/pretreatment_notes_manifest.json` and reuse it without rewriting it
  (Stage 1 checkpoints use its path, size, and mtime); any mismatch fails
  closed. `run_config.json` omits `notes` when it is not configured.
- Stage 2 requires the frozen split file
  `components/tfidf/split_provenance.jsonl` and never resamples folds.
- `run_config.json` redacts API keys; Stage 2 checks model identity
  (`stage2/model_identity.json`) and selection policy on resume. On resume, an
  endpoint whose `/models` list is unreachable for a transport reason defers
  its check to the first request (`_DeferredEndpointCheck`) when the saved
  identity holds a live verification of the same served model on the same
  URLs; the runner is configured from that verification, and the check fails
  the request as exhausted while the endpoint is still down, or stops the run
  if the live identity would configure it differently. A bare `{}` reply to a
  request with a JSON response-format hint is resent once without the hint
  (`runtime_unformatted_response`), within the same deadline and HTTP budget. Selection or
  estimation policy changes on a completed run go through
  `--stage2-only --stage2-reselect`; under `orthogonal_tests`,
  `estimation_trees` is not part of the selection identity, so changing it
  refits only the final estimation. The same holds for
  `modifier_selection.unpenalized_selected_interactions` and
  `unpenalized_events_per_parameter` (`selection_dict()` omits them).
- Diagnostic evidence families (`multi_model.diagnostic_families`) and
  matched-batch evidence are opt-in and do not drive selection.
- External extraction pools can explicitly enable `extraction_llm.allow_model_variants`
  and select per-endpoint `model` IDs. All servers must share a recognized model
  family and compatible tokenization; actual identities are audited and the
  served-ID set is checked on resume. Identical backing models remain the default.
- Outer-fold confirmation (`modifier_confirmation`), the CATE variance
  decomposition (`cate_variance_decomposition`), and the unmeasured-confounding
  sensitivity (`unmeasured_confounding_sensitivity`) in
  `heterogeneity_diagnostics.json` are computed from frozen artifacts after
  every fold finishes; no selection, estimation, or other fold reads them. The
  sensitivity benchmarks are the only part that refits models: per fold, after
  the final estimation, on outer-training rows only, with their own checkpoints
  in `estimation/sensitivity_benchmarks/`.

## Scientific invariants

- Never use oracle columns (`true_*`, `oracle_*`, `ground_truth*`) during
  discovery, extraction, fitting, selection, or handoff construction. Join them
  only after predictions are frozen and hashed.
- In dated-notes mode, notes dated after the index date (and, unless
  `include_index_date` is set, on it) never enter the analysis text; note
  headers state relative days, so calendar dates never enter prompts through
  them. Only the configured note columns are read from the notes table, and the
  per-patient audit is never read by any modeling or LLM step.
- Hash frozen Stage 1 artifacts before loading oracle data for evaluation; the
  attribution and ablation reports and the benchmark aggregate likewise hash
  every Stage 2 artifact they read first, and write only under
  `OUT/evaluation/` or outside the run.
- Tune benchmark settings only on the development seeds of
  `benchmarks/seeds.json`; confirmatory seeds are used once per commit and
  scenario (`docs/benchmarks.md`).
- The sealed evaluation's recipes, protocol, and endpoints are pre-registered in
  `docs/design_notes/pfn_sealed_preregistration_2026-12-09.md`; changes after a
  part is fixed go in its deviation log. Numerical fixes sit behind config
  fields whose defaults reproduce archived legacy outputs bit for bit
  (`tests/fixtures/tabular_pfn_legacy_golden.pt`), while both
  `SparseTabularCausalPFN_2026-12-09` and `MultimodalTabularPFN_2026-12-09`
  evaluate their final `checkpoint.pt` directly with zero checkpoint selection.
- Foundation-model monitoring uses the tier registry's `selection` seeds and
  designs, never the `validation_final` ones; evaluation episode seeds are odd
  and training seeds even (`oci/evaluation/tiers.py`).
- `heldout_bench` test-arm metrics stay sealed: only the sealed evaluator
  (`python -m oci.evaluation.sealed`, and `python -m oci.rounds seal-run`
  through it) reads test-arm data, the test tier prints counts and
  hashes only, and metrics are read only through `unseal`. No training or
  tuning path reads `heldout_bench` test data, and baseline settings
  (`benchmarks/baseline_hparams.json`, `benchmarks/baseline_hparams_explicit.json`)
  change only on the validation tier. The oracle-covariate ceilings (`python -m
  oci.evaluation.sealed ceiling`, documented and engineered) are the one
  evaluation that fits methods on true covariates; they are reporting only,
  read them only through `OracleCovariateReader`, and run on the test tier
  only after `unseal`.
- Prior rounds (`docs/design_notes/prior_rounds_protocol.md`): a round's held-out
  programs are written only after its library is frozen, by a fresh
  `heldout-challenger` that never sees the library, prior or model code, or the
  reserve; the reserve is written once by an isolated `reserve-author` and stays
  sealed until the user explicitly asks to unseal it; held-out programs reach
  the prior designer or a library only after their round is unsealed and folded
  (`benchmarks/prior_rounds/burned/`). The orchestrator never reads library
  internals, program contents, or the barrier workspace, starts the three roles
  only with `python -m oci.rounds barrier run` (fixed prompt templates, no
  added text, never as subagents), and passes them only counts, hashes, and
  aggregate feedback. No role runs without a passing `barrier selftest`; change
  the barrier code (`oci/rounds/barriers.py`, `benchmarks/prior_rounds/agents/`)
  only with a test in `tests/test_rounds_barriers.py`.
- Keep outer held-out rows unavailable to inner-fold discovery, review,
  selection, and definition search.
- LLM prompts never contain dataset paths or names, synthetic-generation
  metadata, known data-generating roles, identifiers, or outer held-out
  information. Prompts that see selection evidence (concept review) accept only
  the allowlisted aggregate evidence bundle.
- Preserve exact row, split, component, architecture, and configuration
  provenance in sidecars.
- Fail closed when text capacity would truncate semantic content.
- The causal forest's internal nuisances and the selection-stage role models
  are elastic nets. Final Stage 2 nuisances (shared with the modifier tests) use
  the configured `stage2.nuisance_learner`: the super learner by default
  (elastic net, histogram gradient boosting, random forest), or `elastic_net`.
  Keep the fitted audit records: stack weights, per-learner and stack CV loss,
  and the elastic-net selected regularization and iteration limits.
- Estimand-informed definition search uses outcome information to choose
  definitions; keep it opt-in and training-only.

## Explicit-feature functionality

Explicit-feature extraction and modeling are supported and must not be removed
as incidental cleanup. The standalone `oci run` model types are:

- `explicit_feature_forest`
- `agentic_explicit_feature_forest`
- `agentic_attention_variable_forest`
- `multi_model_agentic_forest`

Feature contracts are role-aware: `roles: ["confounder"]`,
`roles: ["effect_modifier"]`, or both. Preserve the extraction strategies
(`full_record`, `complete_paged_v1`, `contract_lexical_rag`, `tail`),
complete-note paging and citation validation, extraction caching, the
`multi_model_agentic_forest` extracted-feature review, and the explicit-feature
featurizers. Stage 2 also accepts investigator-specified variables through
`stage2.explicit_features`; their definitions and roles are locked.

## Common commands

```bash
# Install (add --extra local-llm for managed vLLM pools)
uv sync --frozen

# Full or resumed workflow on your cohort
python scripts/run_all_evidence.py --config example_configs/research_all_evidence_multi_model.json

# Stage 1 only, or a subset of architectures
python scripts/run_all_evidence.py --config CONFIG.json --stage1-only
python scripts/run_all_evidence.py --config CONFIG.json --architectures bow_nuisance,tfidf_topics

# Progress, Stage 2-only relaunch, preflight, guarded reselection
python scripts/run_all_evidence.py --config OUT/run_config.json --status
python scripts/run_all_evidence.py --config OUT/run_config.json --stage2-only --preflight-only
python scripts/run_all_evidence.py --config OUT/run_config.json --stage2-only --stage2-reselect

# Bundled synthetic cohorts
./run_synthetic.sh one_conf_one_mod
PRESET=h100x8 ./run_synthetic.sh five_conf_five_mod /path/to/output

# Evaluate frozen Stage 1 outputs against oracle columns
oci-evaluate-stage1 --run-dir OUT --architectures all

# Credit Stage 2 variables to Stage 1 architectures; leave-one-architecture-out reruns
oci-evaluate-attribution --run-dir OUT --oracle
python scripts/ablate_stage1_architectures.py prepare --run-dir OUT --out ABL --stage2-config ENDPOINTS.json
python scripts/ablate_stage1_architectures.py compare --run-dir OUT --ablation-dir ABL --oracle

# Benchmark scenarios: cohorts per cell, run configurations (printed, not launched), aggregate
python scripts/benchmark.py materialize --scenarios S0,S1 --source SOURCE_DIR --out BENCH
python scripts/benchmark.py configs --base CONFIG.json --out BENCH
python scripts/benchmark.py aggregate --out BENCH
./run_benchmark.sh rtxpro6000x8 BENCH --scenarios S0 --sizes 1000 --seeds 101   # all steps, resumable

# HTR-only effects (Stage 1's cross-fitted HTR ensembles, five outer folds at once) and their oracle comparison
python scripts/run_standalone_htr.py run --dataset DATA.parquet --out OUT --seed 101 --devices cuda:0,cuda:1 --jobs-per-device 3 --evaluate

# Standalone explicit-feature workflow
oci run --config example_configs/agentic_explicit_feature_forest_config.json

# Modifier-selection sample-size calculator (needs R with glmnet and jsonlite)
./run_sample_size_calculator.sh                       # dashboard at http://127.0.0.1:8765
./run_sample_size_calculator.sh --config sample_size_calculator/configs/pilot-v2.json --output /tmp/pilot

# Tests
pytest -q
```

## Change checklist

When changing Stage 1 or Stage 2:

1. Update the canonical registry if architecture identity changes.
2. Preserve or deliberately version handoff, checkpoint, and artifact schemas.
3. Test omitted, subset, resume, and missing-artifact behavior.
4. Add architecture-native evaluation metrics without refitting.
5. Verify lightweight imports do not initialize optional runners
   (`tests/test_import_boundaries.py`).
6. Keep CLI flags, config keys, defaults, and output names in
   `docs/configuration.md` in step with the code.
7. Run `git diff --check`, focused tests, the full suite, and a package build.

**Documentation rule:** README.md and CLAUDE.md must stay in sync. When a
change affects user-visible behavior, update README.md and the relevant page in
`docs/` together with this file. Documentation describes current behavior only,
without change-log language.
