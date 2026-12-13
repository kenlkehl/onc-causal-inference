# Prior rounds protocol

The prior rounds measure whether each new training prior of the foundation models
(`SparseTabularCausalPFN` on a program library, and `MultimodalTabularPFN` built on it)
generalizes to causal mechanisms written after that prior was frozen. Each round freezes a
library, takes held-out mechanisms from a challenger who cannot see the library, scores the
round's models on them (a visible val split and a sealed test split), and then folds the
round's mechanisms into the burned set that later libraries may use. A reserve of
mechanisms, written once, is scored by every round's models and stays sealed until the user
asks to unseal it.

Everything runs through `python -m oci.rounds` (`oci/rounds/`). The program file
`benchmarks/prior_rounds/program.json` (schema `oci_prior_rounds_program_v1`) holds every
setting this document names in code font (`targets.tabular`, `novelty.dl_quantile`, ...).
It changes only between rounds, with the user's approval, and each round's
pre-registration records its SHA-256.

## Roles

| Role | Sees | Never sees |
|---|---|---|
| Orchestrator (`.claude/skills/prior-rounds/`) | Command output: counts, hashes, and visible reports | Library internals, spec contents |
| Prior designer | The library, `oci/tabular_pfn/`, `causal_programs/`, burned specs, aggregate feedback | The sealed root, test inputs, challenger work |
| Challenger and reserve author | `causal_programs` documentation, the documented record columns (`python -m heldout_bench.cli schema`); the challenger also burned specs and aggregate feedback | The library, the training code, the sealed root |
| User | Everything visible, unsealed round reports; the reserve only on request | Sealed results before unseal |

The prior designer, challenger, and reserve author run as clean-room Claude Code sessions
(`python -m oci.rounds barrier run`), never as subagents of the orchestrating session. The
Claude Code harness, read-only input copies, and (for the designer) an operating-system sandbox
enforce the columns above; `barrier selftest` checks them before any role runs
([Who sees what](../prior_rounds.md#who-sees-what)).

## Files

| Location | Contents |
|---|---|
| `benchmarks/prior_rounds/program.json` | Round settings |
| `benchmarks/prior_rounds/library/round_NN.json` | Round N's library (`prior_library_v1`); its hash is the SHA-256 of the file bytes |
| `benchmarks/prior_rounds/methods_round_NN.json` | Round N's methods file (`oci_sealed_methods_v1`), written by `register` |
| `benchmarks/prior_rounds/baseline_hparams_raw_x_round_NN.json` | Round N's raw-X baseline settings for tabular cohorts, tuned on round N's visible val split |
| `benchmarks/prior_rounds/baseline_hparams_raw_x.json` | Interim raw-X settings (`interim_untuned`), scored on a visible val split until the round's own file exists |
| `benchmarks/prior_rounds/baseline_hparams_{text_stream,explicit}.json` | The rounds' baseline settings for heldout cohorts (text-stream and explicit suites) |
| `benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json` | The grid that tunes the three settings files (`scripts/tune_cate_baselines.py`, schema `oci_baseline_tuning_v3`) |
| `benchmarks/prior_rounds/baseline_provenance/` | Tuning provenance of the installed settings (`oci_baseline_provenance_v1`): `raw_x_round_NN.json` per round, `text_stream.json`, `explicit_multimodal.json` |
| `benchmarks/prior_rounds/update_policy.json` | The prior designer's update rule (`oci_prior_update_policy_v1`, provisional; designer-only, never in a clean room) |
| `benchmarks/prior_rounds/burned/round_NN/` | Folded specs, plugins, and `index.json` (tag, DL bucket, P bucket, split) |
| `benchmarks/rounds_ledger.jsonl` | Append-only, float-free ledger of every rounds event and sealed run |
| `docs/design_notes/prior_rounds/round_NN_preregistration.md` | Round N's pre-registration |
| `artifacts/prior_rounds/round_NN/{val,test}/` | Tabular inputs (val also its oracles and scores; test carries a `SEALED` marker) |
| `artifacts/prior_rounds/reserve/` | Reserve tabular inputs (`SEALED`) |
| `artifacts/prior_rounds/feedback/round_NN_{designer,challenger}.md` | Aggregate feedback |
| `artifacts/prior_rounds/library_profiles/round_NN/` | `library profile` results (designer material) |
| `$OCI_HELDOUT_ORACLE_ROOT/prior_rounds/` (marked `SEALED`) | `entropy.json`; per round `novelty.json`, `specs/{pool,val,test}/`, `plugins/`, `oracle/`, `staging/`, `sealed_runs/`, `sealed_results/`, `unsealed/`; the same for `reserve/` (`specs/{pool,closed}`) |

heldout_bench program draws live in the `heldout_2026-12-09` export arms themselves
(inputs under `artifacts/heldout_2026-12-09/`, test-arm oracles under the sealed root).

## A round

| Step | Command | Preconditions and effect |
|---|---|---|
| Library | `library check --round N` | Validates the library and prints its hash, the full and mechanism description-length (DL) percentiles of its grammar, and the small-P fractions under the round's training preset |
| Freeze | `library freeze --round N` | Library committed, working tree clean, round N−1 folded, and for N ≥ 2 audited (a current, complete `library profile` of it under the round's own tabular preset, the update policy's standard settings, and the current update policy, and a comparison against round N−1's frozen library under the same settings that does not reject it); from the update policy's `optimizer.applies_from_round`, also a `library optimize` decision that verifies against the committed library and is freeze-ready, or an `override.json` naming the library's SHA-256. Computes the novelty thresholds (stored sealed) and logs `library_frozen` (library, grammar, novelty, program, and update-policy hashes, commit) |
| Training | (outside the tool) | The round's models train on the frozen library |
| Submit | `heldout submit --round N --kind tabular\|record --tag TAG FILE [--plugins DIR]` | After the freeze only; see [Submission](#submission) |
| Close | `heldout close --round N [--allow-short]` | Assigns the pool to val and test; refuses a pool below its targets unless `--allow-short` |
| Generate | `generate --round N --split val\|test [--part all\|tabular\|heldout]` | See [Generation](#generation) |
| Register | `register --round N --tabular RUN [--multimodal RUN]` | Logs each run's final `checkpoint.pt` SHA-256 and writes the methods file; refuses a checkpoint not trained on the frozen round library; fixed once val is scored |
| Validate | `evaluate --round N` | Visible scoring of the val split |
| Pre-register | `prereg --round N` | Writes the pre-registration; commit it |
| Seal | `seal-run --round N --split test` and `--split reserve` | Sealed scoring; counts and hashes only |
| Unseal | `unseal --round N` | The test results of round N |
| Feedback | `report --audience designer\|challenger` | Aggregates after the unseal |
| Fold | `fold --round N` | Copies the round's specs to the burned set |
| Report | `report --audience user` | Progress table |

The reserve: `reserve submit`, `reserve remaining`, `reserve close`, and
`reserve generate [--part ...]`, once, before the first reserve run. `unseal --reserve
--confirm-reserve-unseal` unseals every round's reserve results and prints the reserve
trajectory; it runs only on the user's explicit request and warns that the reserve then
stops being an unbiased progress measure. `status` prints, per round and for the
reserve, what is frozen, submitted, closed, generated, registered, scored, sealed,
unsealed, and folded (counts and short hashes).

## Submission

A spec is a `causal_program_v1` program (`python -m causal_programs`): a tabular program
(`kind: "tabular"`, a whole study at its own P) or a record program
(`kind: "record"`: a treatment and outcome mechanism over the documented columns of the
rendered heldout_bench patient records; `--kind record` on the command line). Each
submission:

1. must validate, carry a tag from `tag_vocabulary`, and, for a record program, require only
   documented columns: the union of every generator's `columns` and every context's
   `context_columns` in `python -m heldout_bench.cli schema --json`; a record program reads a
   column by level (`{"op": "col", "name": ..., "level": k}`) only when the schema documents it
   as `categorical` with `levels`, and reads such a column only by level (binary, ordinal,
   count, and continuous columns are read by value);
2. needs an open slot: at most `targets.tabular` tabular specs, of which at least
   `targets.tabular_small_p_min` have `P <= targets.small_p_max`, and `targets.record` record
   specs (P counts output columns: a categorical column with k levels gives k − 1, latent
   columns none; for a record program, the columns its expressions read). A submission with no
   open slot is refused and not counted;
3. counts against the cap of `submission_cap_multiplier` times the kind's target;
4. is rejected as a `duplicate` when its canonical hash equals a named program of the frozen
   library, a burned spec, or any spec of any round or of the reserve;
5. otherwise is scored under the frozen grammar (with the plugins its library declares registered,
   each hash-checked as training checks them):
   * a tabular spec by its full description length (`causal_programs.description_length`),
     accepted when it is out of the grammar's support (`novelty.accept_out_of_support.tabular`)
     or its bits reach the `novelty.dl_quantile` percentile of programs sampled from the
     grammar;
   * a record spec by its mechanism description length
     (`causal_programs.mechanism_description_length`: link, effect regime, expressions, and
     parameters, with leaves choosing among the program's `requires` entries and a level read
     costing the column's documented level count), computed after `requires` is cut to the
     columns the expressions read, so padding cannot raise it; accepted when its bits reach the
     mechanism percentile or it is out of support (`novelty.accept_out_of_support.record`). A
     level read at or above a documented column's level count is refused as invalid.

   Out of support means structure the grammar does not generate (a disabled operator,
   production, link, regime, or column type, a plugin operator, a count above a maximum) or a
   value outside a parameter grid's range. A value off a grid but within its range is scored at
   the nearest grid value (the lower one on a tie), so a program that differs from a probable one
   only in its parameter values scores as that program.

The thresholds are percentiles of `novelty.quantile_samples` programs sampled from the
grammar branch with seed `novelty.quantile_seed`; the mechanism percentiles use the same
samples. Each accepted spec is labeled with its DL bucket (`lt_p50`, `p50_p95`, `p95_p99`,
`ge_p99` for `novelty.dl_buckets` 50, 95, 99, or `out_of_support`) and P bucket
(`p_buckets`). An accepted spec and its plugin modules move into the sealed pool and the
source files are deleted. The ledger records every counted submission (hash, decision,
reason, DL bucket, P bucket, tag, grammar and novelty hashes). The console prints only
`submission accepted|rejected spec_sha256=… bits=… remaining=…` (or `out_of_support` in
place of the bits): the bits are the challenger's only view of the prior, limited by the
cap. The reserve uses the latest frozen library and `reserve_targets`; `reserve submit`, like
`barrier run --role reserve-author`, is refused until round 1's library is frozen.

## Split assignment

`heldout close` sorts the pool within strata (kind; for tabular specs, small versus larger
P) by `SHA-256(entropy, "split", round, spec hash)` with the sealed entropy and gives the
first `round(splits.val × n)` of each stratum to val, the rest to test. The challenger
cannot choose a spec's split. The reserve pool is closed as a whole.

## Reset

`heldout reset --round N --confirm-reset` (or `reserve reset --confirm-reset`) discards a
pool that turned out to be authored under a faulty rule, before anything was scored. It moves
the scope's sealed specs, plugins, oracles, and staging, and its visible split directories, to
`discarded/reset_KK/` under the scope's sealed directory, keeps the novelty thresholds and the
entropy, and logs `heldout_reset` / `reserve_reset`. The scope's earlier submissions, close,
and generation stay in the ledger but no longer count, so the cap and targets start again
(a fresh role session then authors the pool). A reset is refused once a split of the round is
scored, sealed, pre-registered, or folded (for the reserve: once any pre-registration or
reserve run exists) and once the heldout part is generated. Each reset is recorded in
"Deviations".

`library reset --round N --confirm-reset` discards round N's library freeze so that a revised
library can be frozen in its place. It is refused unless the round's only remaining ledger
entries are its freezes and resets (no undiscarded submission, close, or generation, and
nothing registered, scored, pre-registered, sealed, unsealed, or folded), while a later round's
library is frozen, and, for the latest frozen round (whose grammar scores the reserve's
novelty), while the reserve has an undiscarded pool. It moves the round's sealed novelty
thresholds to `discarded/library_reset_KK/` and logs `library_reset` with the discarded
library, grammar, and novelty hashes and commit; the round's earlier `library_frozen` entries
stay in the ledger but no longer count, and the next `library freeze` computes thresholds for
the new grammar. The ledger does not track training runs: runs trained on the discarded
library are moved aside by hand (`register` refuses a checkpoint whose library hash is not the
frozen one). Each library reset is recorded in "Deviations".

## Generation

`generate` runs two parts, in either order and once each (`--part`); the heldout part can
follow once its corpora are rendered, and runs again while a record program had no compatible
corpus or the coverage record does not account for the arm's finished corpora and draws, until
the split is scored (val) or pinned by a pre-registration (test, reserve).

**Tabular cohorts.** Each tabular spec gets `draws_per_spec` draws. A draw simulates
`tabular.context_pool + tabular.query_rows` rows in one `causal_programs.simulate` call with
seed `prior_round_seed(entropy, round, split, spec hash, draw)`
(`oci.evaluation.tiers`; `int.from_bytes(SHA-256(...)[:8]) >> 1 | 1`, odd, so it never
equals an even training-episode seed; the reserve uses round 0). The first
`context_pool` rows are the context pool and the rest the query rows. Context cohorts take
disjoint consecutive blocks of the pool for the sizes of `tabular.n_ctx_grid` (a size that
no longer fits takes the first rows of the pool: with the 20,000-row pool and the grid 50 to
20,000, the sizes up to 10,000 are disjoint and 20,000 is the whole pool). A context with fewer than
`tabular.min_arm_rows` rows in either arm, or one outcome value in either arm, is left out
and counted. Inputs (`X` with NaN for missing cells, `t`, `y`, query `X`) are visible;
oracles (`true_ite`, `true_y0`, `true_y1`, `true_propensity`) are visible for val (with the
tag, DL bucket, P, P bucket, spec hash, and draw; never the spec) and sealed for test and
the reserve. The bootstrap cluster of a tabular cohort is its spec.

**heldout_bench program draws.** Record specs (with `meta.tag` set to the submitted tag,
which is outside the canonical form) are staged under the sealed root and passed to
`python -m heldout_bench.cli add-draws --arm ARM --prefix PREFIX --draws-per-spec K` (by
subprocess; `oci` never imports heldout_bench) on the split's arm: `validation` for val,
`test_iid` for test, `test_shift` for the reserve (`corpus_pools`), with prefix `rNN_` (or
`reserve_`), `--sealed-root` for test arms, and the specs' plugins (`--plugins`). heldout_bench
evaluates each spec on every compatible finished corpus at no LLM cost, names the draws
`{prefix}{program_sha256[:12]}_d{k:02d}`, marks them `"draw_source": "program"`, writes their
oracles beside the arm's other oracles, and re-finalizes the arm manifest. Its seeds come
from the arm's entropy under its own purposes (`program_labels`, `program_context`). The
generate event records the arm manifests' SHA-256s and the draws added. The bootstrap
cluster of a heldout cohort is its patient world. A split with record specs is complete only
when the coverage record `add-draws --coverage` wrote under the sealed root names the split's
arm, prefix, and `draws_per_spec` and as many corpora as the arm manifest lists as finished,
and, for every record spec, its added, present, and degenerate draws make `draws_per_spec`
per compatible corpus and its draws on the arm are exactly the added and present ones.

**Which draws a reader scores.** `HeldoutInputReader` leaves program draws out by default,
so `sealed_2026-12-09` and the baseline tuning script score designed draws only. A round's
val and test runs read only their prefix's draws; reserve runs read the `reserve_` draws and
the designed draws of `test_iid` and `test_shift`.

## Methods

`register` writes, per cohort source:

* **tabular cohorts:** the round-N `SparseTabularCausalPFN` on raw columns with their
  missingness masks (`oci.rounds.tabular:tabular_pfn_raw`, the run's final `checkpoint.pt`
  with cross-fitted AIPW intervals) and the raw-X baseline suite on round N's own settings
  file `baseline_hparams_raw_x_round_NN.json` (arm mean, T-, R-, and DR-learners with gradient
  boosting, and the causal forest `causal_forest_raw_x`, which is the comparator; each
  baseline imputes, adds missingness indicators, and standardizes on context rows only);
* **heldout cohorts:** the round-N `SparseTabularCausalPFN` on the explicit multimodal
  features (`multimodal_presence_chunks64_rich_2026-12-11`: the structured, presence, SentKM,
  NumKM, and TF-IDF columns of the single run's `multimodal_presence_2026-12-09` from every
  lossless 64-token note chunk, up to 2,048 per patient, failing closed unless 90% of a
  cohort's patients keep 95% of their chunks, with a note timeline over the record realism
  contract's 15 note types), the round-N
  `MultimodalTabularPFN` when registered (on its checkpoint's own feature preset), and both
  baseline suites of the single-run evaluation with the rounds' own settings files
  (`baseline_hparams_text_stream.json`, `baseline_hparams_explicit.json`), the explicit suite on
  the same features as the tabular model (`causal_forest_explicit` is the comparator);
* the round-(N−1) models of round N−1's methods file, for the progress endpoints.

Model entries carry `fm`, `round`, and the registered `checkpoint_sha256`. `register`
refuses a tabular checkpoint, or a given multimodal checkpoint, whose settings do not record
the frozen round library's SHA-256 as `prior_library_sha256`. The ledger entry records each
checkpoint's SHA-256, the prior library and warm-start (`init_from`) hashes its settings
record, and `library_matches`; `prereg` and the sealed run refuse a registration without
`library_matches: true`.

The baseline-settings files change only through `scripts/tune_cate_baselines.py` with
`benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json`, on visible data: the raw-X
suite on each round's val split of tabular cohorts, tuned again every round before its
pre-registration and installed as that round's own file (`baseline_hparams_raw_x_round_NN.json`
beside the grid's `settings_file`, so a later round's tuning never replaces a pinned file;
for each val spec, two of its three draws,
chosen by a salted hash, at every context size), the text-stream and explicit suites on the
designed draws of the `heldout_2026-12-09` validation arm (the single run's tuning cohorts).
Candidates include leaf sizes that scale with the rows a stage is fitted on, the boosting final
stage's included; only candidates whose every tree stage can split at every context size the
suite scores are eligible (`oci.evaluation.cate_baselines.split_feasibility`), and the lowest
mean CATE RMSE among them is selected. The tuning writes files with status
`validation_tuned`; `prereg` and `seal-run` refuse any referenced settings file with another
status, while the visible val split may be scored with interim settings (with a note; until
round N's raw-X file exists, `evaluate` scores the raw-X suite with the interim
`baseline_hparams_raw_x.json`). Each pre-registration hashes the files and pins each file's
tuning provenance, including its baseline preprocessing (`context_preprocessor_v2`) and the
featurizer of its grid suite, which the methods entry must use.

## Scoring and endpoints

The val split is scored visibly (`results.json` and `report.md` in its artifacts
directory). The test split and the reserve are scored through the sealed evaluator
(`oci.evaluation.sealed.seal` with a round run kind: `prior_round_NN_test`, tier
`round_test`; `prior_reserve_round_NN`, tier `round_reserve`): predictions are frozen and
hashed, the input readers are closed, the oracle is loaded, and the results stay under the
sealed root with one ledger entry; the console shows counts and hashes only. Every metric
uses the true ITE on primary cells, with `n_boot` bootstrap replicates for the test split and
the reserve and `feedback_n_boot` for the val split, and carries two intervals. The
program-level interval is primary for the test split and the reserve: it resamples programs,
then the patient worlds within each (a record program's cohorts on every world count as one
program; a tabular spec is its own program, and designed draws keep their world clusters).
The two-stage cluster-bootstrap interval is secondary: it resamples clusters (the spec for
tabular cohorts, the patient world for heldout cohorts) and is conditional on the split's
programs. Every group aggregate, secondary cells and equity strata included, carries both
intervals, and `programs` counts record programs and tabular specs. An interval or p-value
needs at least two top-level clusters (programs for the program-level interval, specs or
worlds for the cluster bootstrap); with fewer it is reported as missing and stays out of the
Holm adjustment. In the reserve's pool, record programs and the designed draws of `test_iid`
and `test_shift` share patient worlds; the program-level index treats each record program and
each designed-draw world as a separate top-level cluster, a nested approximation to the
crossed programs-by-worlds design.

Per round, on its test split, with the program-level p-values Holm-adjusted together (the
primary inference; the cluster-bootstrap p-values form a secondary Holm family):

* `E1:{model}`: each round-N model's `pooled_het_skill` on its source, against 0;
* `E2:{model}`: the paired `pooled_het_skill` of the model minus the source's comparator,
  against 0;
* `G1:{model_N}-{model_N−1}`: the paired `pooled_het_skill` difference of the same model
  family across rounds (the gain from round N's prior on mechanisms new to both);
* `G2:{model_N}-{model_N−1}`: the paired per-cohort `cate_rmse` difference.

Every p-value is two-sided: twice the smaller share of bootstrap replicates on either side of
the null value.

Secondary, unadjusted: every metric per source, and per source by tag, DL bucket, P bucket,
and context size, and (where a source has more than one value) by generator, heldout_bench
arm, and draw source, by the designed draws' mechanism family, and, never pooled with primary
cells, by secondary cell and SES-barrier equity stratum; the in-prior versus held-out gap (a
model's last training-time `eval_cate_rmse` against its held-out `cate_rmse` on cohorts of the
run's `eval_context_size`, omitted when no cohort has that size; P is not matched). The
designer and challenger feedback carries only the source, tag, DL, P, and context-size groups.
The reserve trajectory (per round, each model's skill on the reserve with its program-level
interval, each method listed once) stays sealed.

Each round's test results are development checkpoints: the program has no stopping rule tied
to them, later libraries are designed with knowledge of their aggregate feedback, and the
endpoints are adjusted within a round, not across rounds. The confirmatory measure of progress
is the reserve, written once before any round's results, scored by every round's models, and
unsealed once, on the user's request.

## Pre-registration

`prereg --round N` (after the test split is generated and the checkpoints are registered,
and before any sealed run of the round) writes Part A (the endpoints in words) and Part B,
one JSON block (schema `oci_prior_round_part_b_v1`): the round, `n_boot`, the library,
program, and methods SHA-256s; `primary_interval` (`program_level`); the SHA-256 of each
split's sorted spec hashes and the counts
per kind; the scored models' checkpoints; the input manifests of the test split's sources;
the SHA-256s of `program.json`, the library, the methods file, every baseline-settings file,
and `heldout_bench/FREEZE.json`; `baseline_provenance`, each settings file's tuning
evidence; and the same split fields for the reserve if it is
generated (else `null`, and that round scores no reserve run). `prereg` refuses unless every
referenced baseline-settings file is `validation_tuned` and its installed provenance record
verifies: the approved grid at its SHA-256, the installed file's SHA-256, and the tuning inputs
(for raw-X, round N's visible val tabular manifest; for the heldout suites, the validation arm's
scheduled designed draws). A sealed run refuses unless the
working tree is clean, the pre-registration is committed, every recorded hash matches the
run, the registration records checkpoints trained on the frozen round library, Part B names
the program-level interval as primary, every baseline-settings file is
`validation_tuned`, and the recomputed provenance evidence equals Part B's; it also refuses without `heldout_bench/FREEZE.json` (run `python -m
heldout_bench.cli freeze`, commit it, and write the pre-registration again), and every
scored heldout_bench arm's manifest must carry that freeze record. `unseal` re-hashes the
pre-registration against the ledger entry.

Program draws re-finalize an arm's manifest, which a round's Part B pins. The heldout part
of round N+1's test generation therefore waits until round N's test run (and its reserve
run, when its Part B pins the reserve) is sealed.

## Unseal, feedback, and fold

`unseal --round N` verifies the sealed run and its pre-registration and publishes the
round's report under the sealed root and in `artifacts/prior_rounds/round_NN/test/unsealed/`.
Feedback for the prior designer and the challenger (`report --audience designer|challenger`)
waits for the unseal and holds group aggregates only (by source, tag, DL bucket, P bucket,
and context size, for the models and comparators): no spec contents, hashes, or cohort
identifiers. The designer's version adds the in-prior gap and exploratory paired differences
on shared cohorts per group (current model minus the round's comparator forest, and from round
2 current minus previous checkpoint), each with a program-level interval and its count of
independent programs; only its test section is an input to the update rule
(`benchmarks/prior_rounds/update_policy.json`), the val section is labelled and excluded, and
the reserve never appears. The challenger's adds its submission counts by kind and decision. `fold --round N` (after the unseal) copies the
round's val and test specs and plugins to `benchmarks/prior_rounds/burned/round_NN/`, which
the next library may use and the duplicate check covers. The next library's freeze waits
for the fold.

## Relation to `sealed_2026-12-09`

The rounds supersede the single-run evaluation for model development and reuse its rendered
`heldout_2026-12-09` corpora. The single run's test tier is not run: the designed draws of
`test_iid` and `test_shift` are scored only inside the rounds' reserve, so they stay sealed
until the user unseals the reserve. Its validation-tier tooling reads designed draws only, so
its cohort list is unchanged by program draws (`tests/test_rounds_heldout.py`). Its Part B
stays pending; the `validation` manifest it would pin changes whenever a round adds val
draws. The single run's deviation log records this.

## Deviations

- Round 1, first pool (later discarded by the reset below): it held 29 tabular specs (13 with
  `P <= targets.small_p_max`) against `targets.tabular` = 24. The open-slot count let specs
  with larger P past the tabular total until the count was corrected after round 1's
  submissions. Every spec was accepted before any round-1 result existed, and the user chose
  to keep all 29; the pool was closed with them (11 val and 18 test tabular specs).
- Round 1 and the reserve, novelty gate: both pools were first authored under a gate that
  treated any parameter value off a grammar grid as out of support (so such tabular programs
  were accepted without a description length), refused out-of-support record programs, and
  coded a record program's level read as one of 64 levels. Before any spec was scored, the gate
  was changed: values within a grid's range score at the nearest grid value,
  `novelty.accept_out_of_support.record` is true, and level reads cost the documented level
  count. The frozen thresholds were recomputed under the new code and matched the ledger's
  novelty hashes. Both pools (round 1: 29 tabular and 12 record specs; the reserve: 24 tabular
  and 12 record specs) were then reset with `heldout reset --round 1` and `reserve reset` and
  authored again by fresh challenger and reserve-author sessions; only their tabular parts had
  been generated. The same change fixed the reserve author's prompt, which named the targets
  key `reserve` instead of `reserve_targets`.
- Round 1, note units: after the library freeze, while round 1's tabular stage trained and
  before Stage 3 started or any round-1 result existed, the round's note-derived features
  changed from clauses cut at 96 tokens under a 320-clause cap (`multimodal_presence_2026-12-09`)
  to clause-aware 64-token chunks encoded without truncation
  (`multimodal_presence_chunks64_2026-12-10`), because the clause units dropped about half of
  a long chart's text. The change covers `MultimodalTabularPFN_programs_round01` (its
  feature preset and its Stream-A cache, `artifacts/mmai_v23_multimodal_cache_chunks64`) and
  the explicit features of the heldout-cohort methods (the tabular model and the explicit
  baseline suite). The tabular stage reads no note text and is unchanged. The single run's
  `sealed_2026-12-09` methods keep the clause preset.
- Round 1 and the reserve, second reset (2026-12-11): the re-authored pools (round 1: 24
  tabular and 12 record specs; the reserve: 24 tabular and 12 record specs), closed with only
  their tabular parts generated, were reset again with `heldout reset --round 1` and `reserve
  reset` before any spec was scored or any heldout corpus was rendered. The held-out records
  they were written for are being replaced by longer records with every note type (telephone
  and portal, nursing, and social work included), whose documented columns change
  (`docs/design_notes/record_realism_targets_2026-12-11.md`). Fresh challenger and
  reserve-author sessions write both pools again against the new record schema.
- Round 1, Stage 3: after the library freeze, while round 1's tabular stage trained and
  before Stage 3 started or any round-1 result existed, round 1's Stage 3 was deferred so it
  can train on synthetic training records with the same realism targets and a feature preset
  that keeps every note chunk. The tabular stage and its final checkpoint are unchanged; the
  launcher is stopped after the tabular stage writes its step-45,000 `checkpoint.pt`.
- Round 1, explicit features (2026-12-12): before any round-1 checkpoint was registered and
  before the explicit baseline suite was tuned, the explicit features of the heldout-cohort
  methods (the tabular model on explicit features and the explicit baseline suite) changed from
  `multimodal_presence_chunks64_2026-12-10` to `multimodal_presence_chunks64_rich_2026-12-11`,
  the preset round 1's Stage 3 trains on, because the earlier preset's 320-unit cap drops about
  half of the 64-token chunks of the longest held-out records under the record realism contract.
  The tuning grid's explicit suite (`baseline_tuning_rounds_2026-12-11.json`) moved with it.
- Held-out records (2026-12-11): the `heldout_2026-12-09` records now follow
  `docs/design_notes/record_realism_targets_2026-12-11.md` (about 35 notes and 12,000 words per
  patient at the median, telephone, portal, nursing, and social-work notes included, and notes
  composed of narrative, copied-forward, and imported sections). Only `longitudinal` corpora
  are rendered; `notes_only` corpora are derived from them (the same patients and notes, no
  structured streams) and share their bootstrap cluster. The documented columns
  (`heldout_bench_program_columns_v2`) add six contact-cadence columns. No heldout corpus had
  been rendered at this design and both pools were empty after the second reset.
- Program kind name (2026-12-11): the kind of a program over existing patient records is
  stored as `kind: "record"`, and `--kind record` is the only command-line name for it (the
  `table` and `multimodal` aliases are gone). The kind is part of the canonical form, so
  record programs hash differently than under the old name. The change came with the second
  reset, when no pool held a record program; the frozen round-1 library holds no program of
  that kind, so its hash is unchanged. `program.json` names the kind `record` under
  `targets`, `reserve_targets`, and `novelty.accept_out_of_support`. Ledger entries of the
  discarded pools keep the old name; the reset-aware ledger never counts them.
- Modality naming (2026-12-11): the data kinds of a patient record (notes, labs, encounters,
  vital signs, PRO-CTCAE forms) are called modalities. The documented column
  `has_pro_stream` is now `has_pro_modality` (`heldout_bench_program_columns_v3`; values
  unchanged). No heldout corpus had been rendered and both pools were empty, so no submitted
  program read the old name.
- Submission checks (2026-12-11): `submit` refuses, without counting the submission or using a
  slot, a program whose cell is not `primary` (the general schema allows `secondary_latent` and
  `secondary_positivity`, which the novelty gate would otherwise accept), and a record program
  that no record type of an arm it is drawn on supports (a generator, with one of the arm's
  contexts for the generators with context columns, documenting every column of `requires`
  together; the val and test arms of `corpus_pools` for a round, the reserve arm for the
  reserve). Tabular oracle metadata records the cell (`dgp_cell` in every scored record), and
  loading a tabular oracle without a valid cell fails. Both pools were empty and no round-1
  spec had been scored.
- Split completeness (2026-12-11): `evaluate`, `prereg`, and `seal-run` refuse a split whose
  generated cohorts do not account for every spec assigned to it, before any prediction or
  scored ledger event (`oci.rounds.heldout.split_completeness`). Expected parts come from the
  assigned specs and, for the reserve, its standard arms, whose designed draws never stand in
  for a record program. The tabular manifest must match its generation's hash and hold
  `draws_per_spec` draws of every assigned spec; contexts skipped under the scoring rule are
  counted, and a spec with no usable context in any draw is counted as degenerate without
  blocking. A record program with no draw under the split's prefix is degenerate (compatible
  corpora, no usable draw), incompatible (no compatible corpus), or missing, from a per-program
  coverage record that `add-draws --coverage` writes under the sealed root; incompatible and
  missing programs block. While a program had no compatible corpus, `generate --part heldout`
  may run again until the split is scored or pinned by a pre-registration. Part B adds
  `completeness` (the test split's and the generated reserve's counts), the reserve block adds
  `context_sizes`, and the sealed run refuses when the current counts differ from Part B.
  `prereg` also refuses a generated but incomplete reserve. Previously a tabular-only
  generation could pass as a complete split, an incompatible record program left no trace,
  and the reserve's designed draws could hide missing program draws. No split had been scored.
- Program-level intervals (2026-12-11): every endpoint and group aggregate also reports a
  program-level interval (`program_ci_low`, `program_ci_high`, `program_p_value`, with counts
  `programs` and `program_clusters`; the endpoints' `program_p_holm` is a separate Holm family)
  from a nested bootstrap that resamples record programs (`dgp_program_sha256`) and then
  patient worlds within each program; tabular cohorts already cluster by spec and designed draws
  keep their world clusters, so without record-program draws it equals the existing interval.
  The endpoints, their cluster-bootstrap intervals, and their Holm adjustment are unchanged;
  which interval is primary is left to the user before round 1's pre-registration. The
  existing interval treats one program's draws on different worlds as independent and is
  conditional on the split's programs. No split had been scored.
- Raw-X baselines and baseline settings (2026-12-11): the baselines' context-only preprocessing
  is now `context_preprocessor_v2` (missingness indicators selected independently of the
  observed values' variance, and a constant zero column when a context has no usable column;
  see the 2026-12-11 baselines row of the single run's deviation log). Part B adds
  `baseline_settings`: each referenced settings file's `status` and the tree stages that cannot
  split at the context sizes scored (`baseline:stage:nN`,
  `oci.evaluation.cate_baselines.split_feasibility`); `prereg`, `seal-run`, and Part A note any
  settings file that is not `validation_tuned` or cannot split, without refusing. With the
  bundled settings the raw-X causal forest cannot split at 50, 100, or 200 context rows, the
  R- and DR-learners' final stages cannot split at 200 or fewer, and some per-arm outcome and
  nuisance stages cannot split at 50 to 200; the explicit suite's forest and final stages
  cannot split at 100 or 200. The settings files are unchanged and change only on the val
  split. No split had been scored.
- Primary interval (2026-12-11, the user's decision before round 1's pre-registration): the
  program-level interval is primary for the round endpoints of the test split and the reserve.
  Each endpoint's conclusion uses `program_ci_low`, `program_ci_high`, `program_p_value`, and
  `program_p_holm` (the endpoints' program-level p-values Holm-adjusted together); the
  two-stage cluster-bootstrap interval stays reported as a secondary interval, conditional on
  the split's programs, with its own Holm family. Part B records `primary_interval:
  "program_level"`, Part A states it, the sealed run refuses a Part B without it, and the
  round, progress, and reserve-trajectory reports show the program-level interval first. The
  single run (`sealed_2026-12-09`) is unchanged. No split had been scored.
- Baseline tuning grid (2026-12-11, the user's decision): the rounds' baselines are tuned with
  their own grid, `benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json` (schema
  `oci_baseline_tuning_v3`), because `benchmarks/baseline_tuning_v2.json` is pinned by the
  single run's pre-registration. The grid adds row-scaled leaf candidates (a causal-forest leaf
  of 5% of the rows, and a boosting final-stage leaf of 5% of the rows beside the existing
  square-root-scaled one) and selects only among candidates whose every tree stage can split at
  every context size the suite scores. Its raw-X suite tunes
  `benchmarks/prior_rounds/baseline_hparams_raw_x.json` on each round's visible val split of
  tabular cohorts (two of each spec's three draws), tuned again every round before its
  pre-registration, with the per-arm outcome models' settings of
  that file (all features) as its first candidates. The heldout baseline suites now read the
  rounds' own settings files, `benchmarks/prior_rounds/baseline_hparams_text_stream.json` and
  `benchmarks/prior_rounds/baseline_hparams_explicit.json` (interim values copied unchanged from
  the single run's files, which stay pinned by its pre-registration), tuned on the designed
  draws of the validation arm with the explicit suite on the rounds' 64-token-chunk features.
  No settings value changed, and no split had been scored.
- Tuned baseline settings required (2026-12-11, the user's decision): `prereg` and `seal-run`
  (the test split and the reserve) refuse unless every baseline-settings file the round's
  methods file references has status `validation_tuned`, as the single sealed run requires;
  the sealed run's protocol check refuses it too. The visible val split may still be scored with
  interim settings (`evaluate` prints a note). Tree stages that cannot split at the scored
  context sizes remain a printed note and a Part A list, not a refusal. This replaces the
  note-only handling of settings status in the raw-X baselines bullet above. No split had been scored.
- Designer feedback and baseline provenance (2026-12-11, from an external review of the update
  process, docs/pfn_prior_rounds_plan.md): designer feedback adds exploratory paired differences
  on shared cohorts within each feedback group (current PFN minus the round's comparator forest
  on CATE RMSE, and from round 2 current minus previous checkpoint as G1 skill and G2 RMSE), each
  with a program-level 95% interval and its count of independent programs (fewer than five
  flagged), unadjusted for multiplicity, for val and test and never the reserve; the unsealed
  test section is the only input to the update rule and the val section is labelled and excluded.
  The pre-registered endpoints and Holm families are unchanged. Baseline settings carry tuning
  provenance (`oci_baseline_provenance_v1`, `benchmarks/prior_rounds/baseline_provenance/`);
  `prereg` and `seal-run` verify it (raw-X against round N's val tabular manifest, the heldout
  suites against the validation arm's scheduled designed draws, which program draws do not
  change, and both against the grid and settings SHA-256s), and Part B pins it under
  `baseline_provenance`. No split had been scored, no pre-registration written, and no settings
  value changed.
- Prior designer's update rule (2026-12-11, from the same review): after round 1's library freeze
  and before any round-1 result existed, the designer's procedure gained a library profiler
  (`library profile`) and a versioned, designer-only update policy
  (`benchmarks/prior_rounds/update_policy.json`, provisional, protected from designer patches).
  The policy uses unsealed test aggregates only (validation excluded, the reserve never), allows
  at most two weaknesses and at most five points of top-level mass moved per round, fixes the
  first update's candidate set (unchanged, the review's settings A and B, an intermediate
  setting, and a role-only ablation, judged by target bands, guardrails, and functional
  counterparts) and later updates' steps of 2 or 5 percentage points per selected weakness, and
  fixes the target bands, guardrails, and exploration and confirmation seeds. The training
  library refuses record-kind named programs with an explicit message; burned record specs are
  deferred to the planned Stream C route and never relabeled as tabular. From round 2,
  `library freeze` refuses a library whose saved profile is missing or stale or whose saved
  comparison does not set it against round N−1's frozen library (the user's decision), so an
  outdated audit cannot authorize a changed library. Round 1's frozen library and its training
  are unchanged; its profile reproduces the review's measurements.
- Round 1 restart (2026-12-11, the user's decision): with both round-1 pools empty after the
  second reset and nothing of round 1 registered, scored, or pre-registered, round 1's tabular
  training on library `4476ade0…` was stopped at step 26,743 and discarded (moved to
  `artifacts/prior_rounds/superseded/`), and round 1's library was replaced before training
  restarted from scratch. `library reset --round 1` discarded the old freeze (its novelty
  thresholds moved to the sealed `discarded/library_reset_01/`), and the revised library was
  frozen in its place. The revision applies the update policy's first-comparison procedure to
  round 1 itself: the candidates unchanged, A, B, intermediate, and role-only were profiled
  against the old library on the policy's exploration seeds; B was rejected by the cost
  guardrail (2.27 times the old mean expression nodes against a cap of 2); and the
  intermediate setting (every changed medium and complex grammar parameter halfway between the
  old library and B) had the smallest summed distance outside the target bands on the
  exploration seeds and on each of the three confirmation seed sets, passing every guardrail.
  The rule for the confirmation sets (lowest mean distance among candidates passing on all
  three) was written down after the exploration comparison and before any confirmation profile.
  The top-level mixture, named programs, padding, small-P targets, and Stream-B fraction are
  unchanged (`benchmarks/prior_rounds/library/round_01.md`, "How the grammar settings were
  chosen"). This supersedes the plan, in the "Round 1, Stage 3" entry, to keep the step-45,000
  tabular checkpoint of the old library. Fresh challenger and reserve-author sessions write both
  pools after the re-freeze, so their novelty is scored under the new grammar.
- Library profiler and update policy (2026-12-12, external methods review
  `docs/methods_review_2026-12-12.md`, items 5–7): after round 1's re-freeze and before any
  round-1 result existed, the profiler's functional effect inputs changed from any change in the
  risk difference, which baseline-risk inputs produce through the link's curvature, to a change
  in the effect equation's score that moves the risk difference through that score alone; the
  old measure is reported separately (`rd_*`). Explicit `--library` files equal to the
  baseline are kept in a comparison. A candidate with a skipped target, guardrail, or
  functional counterpart is rejected as incomplete. Comparisons refuse profiles with different
  settings, presets, or profiler code. Each functional counterpart has a direction in the
  policy, signed by its target's change, and needs a strictly positive gain at zero slack. From
  round 2, the freeze gate also requires a definitive, unskipped profile under the policy's
  standard settings and the current policy SHA-256. Rerunning round 1's five-candidate
  comparison on the exploration seeds under the corrected profiler gave the same guardrail
  outcomes, summed distances, and ranking (intermediate first; B rejected by cost), so round 1's
  library choice stands; its studies with two or more functional effect inputs are 1.8% → 6.2%
  rather than the old measure's 25.6% → 27.8% (`benchmarks/prior_rounds/library/round_01.md`).
- Methods review fixes (2026-12-12, from an external methods review): `register` refuses a
  tabular checkpoint, or a given multimodal checkpoint, whose settings do not record the frozen
  round library's SHA-256, and `prereg` and the sealed run refuse a registration without
  `library_matches: true` (the protocol already stated the refusal). Round N's raw-X settings
  are installed as `baseline_hparams_raw_x_round_NN.json`, which round N's methods file names,
  so a later round's tuning no longer replaces a file an earlier round pinned; `evaluate` scores
  the visible val split with the interim `baseline_hparams_raw_x.json` until round N's file
  exists. The provenance check adds the baseline preprocessing and the grid suite's featurizer,
  which Part B pins. Intervals and p-values need at least two top-level clusters (before, a
  single program or world gave a within-cluster interval and a p-value near zero), secondary
  cells and equity strata carry the program-level interval, and `programs` counts tabular specs.
  Part A states the endpoints as tests against 0 with two-sided p-values, as computed. A record
  program may read only documented categorical columns by level (before, a level read of any
  other column was accepted, priced at 64 levels, and evaluated as the plain value), and reads
  those only by level. Split completeness requires a current coverage record and exact draw
  accounting per record program, and `generate --part heldout` runs again while the record is
  stale. Novelty grammars register only the plugins their library declares, hash-checked.
  `reserve submit` waits for round 1's freeze, as the reserve author's session does. The prior
  designer's clone receives only `*_designer.md` feedback, its shell cannot read the main
  checkout's feedback directory or any `artifacts/prior_rounds/*/val/`, and the files it may not
  edit are read-only and denied to its shell's writes. At the time, round 1's tabular training
  was running on its frozen library, nothing of round 1 was registered, generated, or scored,
  its challenger pool was open with programs accepted under the earlier level rule, and the
  reserve pool was empty.
- Round 1, third pool reset (2026-12-12, the user's decision): after the methods review fixes
  above, round 1's challenger pool (stopped mid-session with 23 tabular and 12 record programs
  accepted) was discarded with `heldout reset --round 1 --confirm-reset`. Its record programs
  had been accepted under the earlier `level` rule and against the earlier documented-column
  schema (encounter rules and `pro_recency_days`), and their contents are sealed, so they could
  not be rechecked. Nothing of the pool had been generated or scored. A fresh challenger session
  wrote the pool under the revised rules; the reserve pool was still empty.
- Update policy after round 1's restart (2026-12-12, the user's decision): the policy's first
  comparison (unchanged, A, B, an intermediate setting, and a role-only ablation), written for
  round 2's library, chose round 1's restarted library and is not rerun. A and B are absolute
  settings: against the intermediate library, B's cost ratio would fall from 2.27 to about 1.5,
  so a rerun would raise depth whatever the feedback says. From round 2 every update compares
  unchanged with steps of 2 and 5 percentage points, in each supported weakness's event or, with
  no supported weakness, in each target the last frozen library misses (after round 1: four or
  more inputs, multivariable effect equations, and zero effect among intended crossovers).
  Burned record programs enter a library through its `stream_c` section (disposition
  `stream_c_record_program`; one that reads a column the rich-records cache does not document
  stays `deferred_stream_c`), with `stream_c.record_program_prob` at most 0.10 (provisional) and
  weights normalized within tag families. The profiler gains a Stream C layer (binding success,
  record-program share, and functional inputs of the bound programs on the cache's documented
  columns), and the policy a guardrail on Stream C binding success (at most 5 points below the
  previous library), which enters the round-2 freeze gate when the round's multimodal preset
  draws Stream C. The prior designer's clone links the main checkout's Stream C caches, denied
  to its writes and file tools. Round 1's frozen library, its training, and its pools are
  unaffected.
- Deterministic library update (2026-12-12, the user's decision): from round 2 (the update
  policy's `optimizer.applies_from_round`) the routine library update is code, `python -m
  oci.rounds library optimize --round N` (`oci/rounds/optimizer.py`; plan:
  `pfn_prior_optimizer_plan_2026-12-12.md`), not the prior designer. The trusted side checks that
  round N−1 is frozen, unsealed, and folded, and exports an input bundle (round N−1's library, the
  update policy, the folded programs, the typed test feedback `oci_prior_feedback_v1` that
  `report --audience designer` writes from the unsealed test summary only, optional probe
  results, presets, and the rich cache's documented columns) to a worker subprocess without the
  sealed root or the barrier workspace in its environment. The worker builds the replay control
  (the named group at a fixed top-level mass, folded record programs only in `stream_c`), selects
  at most two supported weaknesses, searches the policy's listed grammar parameters within
  bounds on reduced and full profiles, locks one finalist per step before confirmation, and
  adopts a finalist only if it beats the control by the policy's common-goal objective on every
  confirmation seed set; otherwise it keeps the control. No LLM chooses parameters or the winner.
  The prior designer reviews the decision's review list, new mechanism families, and changes to
  the search space, which change the policy through the between-round approval. From that round
  `library freeze` also requires the decision to verify against the committed library (recomputed
  from the saved profiles) and be freeze-ready, or an `override.json` naming the library's
  SHA-256 with a reason and who decided; the `library_frozen` entry records `optimizer:
  decision` or `override` with the file's SHA-256. Round 1's library, its freeze, and its pools
  are unaffected; the policy's SHA-256 changes, so round-1 profiles report stale until
  recomputed.
- Optimizer rules revised before any optimizer run (2026-12-12, after a methods review; no round
  has been optimized, so no decision changes):
  - Confirmation: a winner passes every per-set check on every confirmation seed set (guardrails,
    functional checks, a positive objective gain on the control, each selected event moving in
    its direction with its functional counterpart moving as the policy's `functional_direction`
    says, and a bounded standing increase); its mean gain over the sets must reach the required
    gain, the smaller of `objective.min_gain` and the gain of fully reaching the smallest step's
    goal on one searched measure (a step goal capped at a band boundary or saturation counts its
    capped move), so a candidate that fully reaches a step goal can qualify; and each selected
    event's improvement must have a positive Newcombe lower bound on the confirmation draws
    pooled over the sets (`confirmation.event_rule: pooled_newcombe_lower_bound_positive`). The
    first rules required `min_gain` and a Newcombe-supported event on each set separately, which
    a 2-point step at a 0.05 tolerance could never pass and which had little power per set.
  - Search space: base-block paths every grammar regime overrides are never searched (a grammar
    samples only through its regimes); the policy's role parameters name regime paths, and a
    proposal whose sampling law equals the control's or an earlier proposal's is skipped.
    Factors apply to round N−1's value of each path (base and regime changes never compound), and
    the entries of one probability vector are renormalized once, over the keys the parameter
    spec does not list in `hold_fixed` (the crossover share moves against benefit and harm, the
    null share held). Practical ties compare the change size at 9 decimals (reciprocal factors
    are the same size), then the score, then the hash. Screening keeps any layer a searched goal
    needs and ranks on the goals a screening profile has (the others are reported as
    unscreened); screening effective draws rise from 150 to 500.
  - Inputs: a folded spec may use only its own plugin's operators and those of round N−1's
    library (each folded plugin is registered when its spec is checked and released when the spec
    is not accepted; a name collision excludes the spec), and the run releases every operator it
    registered. Non-primary-cell specs of both kinds are excluded; round N−1's carried record
    programs are checked against the rich cache's documented columns; round N−1's `stream_c`
    section is carried unchanged while Stream C is inactive. Probe signals are kept apart by
    simulator. Profiles must match the bundle's round and, when Stream C trains, its rich-cache
    manifest. The feedback export refuses a summary labelled as validation, reserve, or another
    round. `library optimize --verify` also runs after the round's freeze.

## Ledger events

`library_frozen`, `heldout_submitted`, `reserve_submitted`, `heldout_closed`,
`reserve_closed`, `heldout_generated`, `reserve_generated`, `heldout_reset`, `reserve_reset`,
`library_reset`, `checkpoints_registered`,
`val_scored`, `prereg_written`, `test_sealed`, `reserve_sealed`, `test_unsealed`,
`reserve_unsealed`, `folded`. Each carries `round` (an integer, or `"reserve"`); the sealed
and unseal entries carry the sealed evaluator's fields (run kind, tier, digests, code and
pre-registration hashes). From the update policy's `optimizer.applies_from_round`,
`library_frozen` also carries `optimizer` (`decision` or `override`) and `optimizer_sha256`. No
entry holds a floating-point value.
