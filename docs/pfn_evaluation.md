# Evaluating the causal foundation models

This page describes how the in-context causal foundation models (the tabular
`SparseTabularCausalPFN` in `oci/tabular_pfn/` and the multimodal models in
`oci/longitudinal/`) are evaluated against classical baselines, and how the
held-out cohorts for that evaluation are generated. The generator's design is
specified in [the held-out benchmark specification](design_notes/heldout_benchmark_spec.md).

## Tiers

| Tier | Data | Use | Who sees metrics |
|---|---|---|---|
| Development | Suites 1–4, Eval 1 and 2, the S0 development seeds | continuity with earlier experiments | everyone; reported as development results |
| Validation | `heldout_bench` `validation` arm (both generators) | tuning, checkpoint selection, baseline settings | everyone |
| Sealed test | `heldout_bench` `test_iid` and `test_shift` arms | scored once per run kind; metrics only at `unseal` | nobody until both run kinds are logged |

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
with 10,000 replicates (`--n-boot`): corpora with replacement, then
data-generating draws with replacement within each drawn corpus. A draw's
cohorts (its context sizes, which share the corpus's query patients and the
draw's true effects) are resampled together, and each replicate is the
equal-weight mean of the cohorts drawn (for `pooled_het_skill`, the pooled
ratio over them). Paired method differences are bootstrapped the same way and
carry two-sided bootstrap p-values, the smallest of which is `2 / (n_boot + 1)`.
The primary endpoints, Holm-adjusted within each arm, are P1, the
`pooled_het_skill` of each model, tested against 0; P2, its paired CATE RMSE
minus the methods file's `primary_comparator`; P4, its paired CATE RMSE minus
the zero reference; and, at unsealing, P3, run 2 minus run 1 per model lineage
(paired CATE RMSE and pooled heterogeneity skill). At unsealing, run 2's re-predictions of run-1 models
check determinism and are not tested again, so an arm's family holds P1, P2,
and P4 of the run-1 models and of the run-2 models run 1 did not have, and P3.

The primary endpoints and the main tables (per arm, per arm and generator, and
per arm, generator, and context size) use the true ITE on primary cells only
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

The baselines run as two suites, each a `baselines` entry of the methods file
with its own featurizer and settings file:

| Suite | Featurizer | Settings | Baselines |
|---|---|---|---|
| `baselines` | `oci.evaluation.sealed_featurizers:text_stream`: TF-IDF SVD of the notes, the most recent value of every `words number` pair, and the structured stream summary | `benchmarks/baseline_hparams.json` | all, under their own names |
| `baselines_option_a` | `oci.evaluation.sealed_fm_methods:option_a`: the Option-A matrices the tabular PFN conditions on (same backbone, preset, and per-patient encodings) | `benchmarks/baseline_hparams_option_a.json` | arm means, the gradient-boosting learners, and the causal forest, named with `_option_a` |

The elastic-net learners run only on the text-stream features; on the
Option-A matrices (several hundred columns) their nuisance cross-validation
would cost more than every other method together. The P2 comparator is the
causal forest on the Option-A matrices (`causal_forest_option_a`), so P2
compares each model with a classical estimator given exactly its features.
Both featurizers fit every piece on the cohort's context rows. With `--jobs`
above 1 a suite's cohorts are featurized in the main process in cohort order
(so the Option-A featurizer, which needs a GPU, encodes each corpus once) and
fitted in worker processes.

Settings may change only on the validation tier. They were chosen by
`scripts/tune_cate_baselines.py run` from the grid declared in advance in
`benchmarks/baseline_tuning_v2.json` (an earlier one-suite grid,
`benchmarks/baseline_tuning_v1.json`, chose the settings the v2 grid starts
from):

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

`oci/evaluation/pfn_inference.py` adds statistical inference to the PFNs:
cross-fitted nuisances, an AIPW ATE with an influence-function interval, and
the best linear projection test. Each primary group of a validation or
unsealed report also tabulates interval coverage and width for the methods
that give intervals: the ATE intervals of the foundation models, the doubly
robust baselines, and the causal forest (scored against the context rows' mean
true ITE), and the forest's per-patient CATE intervals.

The development scripts report the same harness:
`oci.tabular_pfn.cli evaluate`, `oci.longitudinal.option_b evaluate`,
`oci.longitudinal.mmai_v23 evaluate`, `scripts/eval_multimodal_suite.py`
(classical baselines on Suites 2–4; `--baselines`, `--no-baselines`), and
`scripts/eval_n5000_raw_notes.py` (predictions are frozen and hashed before the
oracle columns are read) each add a `harness` block.

## Generating held-out cohorts

`heldout_bench/` (a top-level package outside the wheel) generates the
validation and sealed-test cohorts. It never imports `oci` or `synthetic_data`,
uses its own contexts, mechanisms, and HTTP clients, and writes every note with
a model family used nowhere in training or tuning: Claude Haiku 5.5 through a
Databricks Unity AI Gateway endpoint (`--writer databricks`, authenticated by
the Databricks CLI login of the `--databricks-profile`, default
`unity-gateway`). The writer guard refuses Nemotron, Gemma, gpt-oss, and
Qwen-family models. Claude 5.5 models take no temperature, top-p, or seed, so a
rerun is byte-identical only from the request cache. Two
generators produce each arm in the Suite 2 row schema: `notes_only` (dated
notes, empty structured streams) and `longitudinal` (notes plus labs,
encounters, vitals, and PRO-CTCAE forms from a latent physiological
simulation).

```bash
# Dry run with the echo writer (any non-default input root)
python -m heldout_bench.cli generate --arm pilot --input-root /tmp/hb_dry --fake-writer
# Pilot with the real writer, then its throughput and QC report
WRITER="--writer databricks --model ai_gateway_model_services_prod.<schema>.<schema>-claude-haiku-5-5"
python -m heldout_bench.cli generate --arm pilot $WRITER
python -m heldout_bench.cli finalize --arm pilot
python -m heldout_bench.cli report --arm pilot
# Validation arm (resumable; --generator and --corpus restrict the work)
python -m heldout_bench.cli generate --arm validation $WRITER
# Supplement draws for corpora generated before them (no writer; resumable)
python -m heldout_bench.cli supplement --arm validation --jobs 16
python -m heldout_bench.cli finalize --arm validation
python -m heldout_bench.cli verify --arm validation
# After the specification is approved: record its hash and the code hash
python -m heldout_bench.cli freeze
# Test arms (need the freeze record and the sealed root; output is counts and hashes)
export OCI_HELDOUT_ORACLE_ROOT=/path/outside/the/repository   # holds a SEALED marker file
python -m heldout_bench.cli generate --arm test_iid $WRITER
python -m heldout_bench.cli finalize --arm test_iid
```

Each validation corpus also has one supplement draw after its 12 scheduled
ones (`d12`): structural positivity on notes-only corpora and MNAR
documentation on longitudinal ones, the cells that otherwise appear first in
`test_iid`. Supplement draws take the draw indices after the shuffled schedule
and are fitted to the corpus's saved patient table, so they need no writer and
leave the scheduled draws unchanged; `generate` adds them to a new corpus, and
`supplement` (`--generator`, `--corpus`, `--n-simulated`, `--jobs` corpora in
parallel) to a corpus generated before them. Test arms have none.

`generate` options for the writer: `--writer databricks` (`--model` is the full
gateway endpoint name; `--databricks-profile`, `--databricks-host`, `--effort`,
default `low`) or `--writer openai` (`--base-url`, `--model`, `--api-key-env`);
`--max-tokens` (default 4,000 for the gateway, which counts thinking, and 900
otherwise), `--workers` (concurrent patients, default 32),
`--allow-fallback-writer`, and `--fake-writer` (echo writer for dry runs). The
`report` subcommand prints, per corpus, the first-attempt fact pass rate,
repairs by reason, drops, truncations, tokens, and patients per hour.

Inputs go to `artifacts/heldout_v1/{arm}/` (`--input-root`). Validation and
pilot oracles sit beside their inputs; test-arm oracles, render caches, QC
details, and the test seed entropy live under
`$OCI_HELDOUT_ORACLE_ROOT/heldout_v1/`. Requests are cached by their SHA-256,
so an interrupted `generate` resumes and a rerun is byte-identical.

## The sealed evaluator

`python -m oci.evaluation.sealed` predicts, freezes, and scores methods listed
in a methods file (schema `oci_sealed_methods_v1`; `oci/evaluation/sealed_methods.py`):

```json
{"schema_version": "oci_sealed_methods_v1", "primary_comparator": "causal_forest",
 "methods": [{"name": "baselines", "kind": "baselines", "spec": "benchmarks/baseline_hparams.json",
              "featurizer": {"kind": "python", "factory": "oci.evaluation.sealed_featurizers:text_stream"},
              "role": "baseline"}]}
```

The foundation models run through two factories in
`oci/evaluation/sealed_fm_methods.py`. `benchmarks/sealed_methods_run1.json`
lists the run-1 methods: both baseline suites, PFN v5 s45k, Option B v8 s1300,
frozen-head s100, and co-adapt s1200. `benchmarks/sealed_methods_run2.json`
lists the run-2 methods: the same baseline suites, PFN `v5_fixed` s45k and
co-adapt `coadapt_fixed`, and re-predictions of the four run-1 models. A `lineage` tag
(`tabular_pfn`, `coadapt`) pairs each retrained model with its run-1
predecessor for P3; the re-predictions carry none.

| Factory | Method | Features |
|---|---|---|
| `oci.evaluation.sealed_fm_methods:tabular_pfn` (`run_dir`, `checkpoint`: `final` = `checkpoint.pt` or `best`, `feature_preset`, `backbone`, `crossfit_folds`, `device`) | `SparseTabularCausalPFN` zero-shot | Option-A text features, preset `sent_256_num_128_tfidf_192` by default: TinyOncBERT sentence-concept MaxSim, note-number concepts, and deduplicated clinical TF-IDF. Longitudinal cohorts add the 220-column structured stream summary; notes-only cohorts add the 16 note-timeline columns instead |
| `oci.evaluation.sealed_fm_methods:option_b` (`run_dir`, `checkpoint`: `best` by default, `crossfit_folds`, `device`, `backbone`) | A Stage-3 multimodal model | Its checkpoint's own feature preset plus its learned temporal columns, through the hybrid head. Notes-only cohorts use the model's notes-only path, longitudinal cohorts the multimodal path |

Both factories:

* fit every feature (concepts, vocabulary, scaling) on the cohort's context rows
  only;
* report the per-arm posterior means and SDs and the propensity for the query
  rows;
* add a cross-fitted AIPW ATE interval (5 folds by default, `crossfit_folds: 0`
  turns it off), which re-conditions the head on context folds and reuses the
  cohort's label-free features.

TinyOncBERT encodes one patient at a time, and the encodings are cached for the
current corpus. A patient's encoding therefore depends only on that patient,
and a cohort's features do not depend on which cohorts were predicted first.
The identity records the checkpoint SHA-256, the backbone SHA-256, and the
numerics format (`format_version`), which `run1` requires to be 1. Run these
methods with `--jobs 1` on a GPU. By default (`deterministic: true`) the
adapters switch PyTorch to deterministic algorithms with a fixed cuBLAS
workspace, so repeated runs on the same GPU type and software give identical
prediction digests.

```bash
# Validation (or pilot): predict, freeze, verify, score, and print the report
python -m oci.evaluation.sealed run --tier validation --run-kind pool5000 --methods METHODS.json
# Sealed test: run1 on the legacy (format 1) checkpoints, run2 with the pre-registered fixes
python -m oci.evaluation.sealed run --tier test --run-kind run1 --methods METHODS.json \
  --preregistration docs/design_notes/pfn_sealed_preregistration.md
python -m oci.evaluation.sealed status
python -m oci.evaluation.sealed unseal
```

Each run reads only the input files (an allow-list of columns, every file
checked against the arm manifest), writes per-cohort predictions and their
SHA-256 digest, re-verifies them, closes the input reader, and only then loads
the oracle. On the test tier the console and logs show counts and hashes only
(a float in any message is an error); metrics are written to
`$OCI_HELDOUT_ORACLE_ROOT/sealed_results/<run_kind>.json`, and the ledger
`benchmarks/sealed_ledger.jsonl` records the checkpoint, manifest, tier
registry, pre-registration, baseline-settings, and evaluation-code hashes with
the git state and prediction digest. Each run kind is sealed once, `run1`
before `run2`. `unseal` refuses until both are logged with matching hashes,
then writes and prints one report covering both runs, the primary endpoints
(Holm-adjusted), the run-2-minus-run-1 change per model lineage, and whether
re-predicted methods reproduced their run-1 predictions.

### Oracle-covariate ceilings

`python -m oci.evaluation.sealed ceiling` runs the methods of an
oracle-covariate methods file on each cohort's true patient characteristics
instead of its records, scores them like any run, and with `--compare` reports
per-cohort paired differences from an ordinary run of the same methods. The
covariates come from the `oracle/world.parquet` table beside each corpus's
oracle, in one of two forms, named by the methods file's `covariates`:

| `covariates` | Methods file | Run kind | Covariates |
|---|---|---|---|
| `documented` | `benchmarks/sealed_ceiling_documented_methods.json` | `documented_covariate_ceiling` | What a perfect reader of the record would extract: the raw values the notes state (demographics, labs, ECOG, comorbidities, frailty deficits, medication count, neuropathy grade, and the context's disease features), with each value a patient's notes do not document (`doc_<name>` false) set missing. The quantities the mechanisms derive from them (creatinine clearance, the polypharmacy deficit, frailty count and index, the Calvert term, guideline bands, the LDH ratio) and the mechanisms' stream summaries are left out; longitudinal cohorts add the structured-stream summary every featurizer computes from the inputs |
| `engineered` | `benchmarks/sealed_ceiling_engineered_methods.json` | `engineered_covariate_ceiling` | Every column except identifiers (`patient_id`, `patient_index`, `is_query`), documentation flags, and latent variables (`latent_*`, which no record states): the raw values regardless of documentation, plus the derived indices and, for longitudinal corpora, the stream summaries the mechanisms use |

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
PFN v5 s45k and PFN `v5_fixed` s45k, and the tabular heads of Option B v8
s1300, co-adapt s1200, and co-adapt `coadapt_fixed` (`compare_to` names a
method's counterpart in the ordinary run; frozen-head s100's head is PFN v5
s45k unchanged).

| Factory | Method |
|---|---|
| `oci.evaluation.sealed_ceiling:oracle_covariates` (`covariates`) | Featurizer for a `baselines` entry |
| `oci.evaluation.sealed_ceiling:tabular_pfn` (`run_dir`, `checkpoint`, `crossfit_folds`, `device`, `covariates`) | `SparseTabularCausalPFN` zero-shot on the true covariates |
| `oci.evaluation.sealed_ceiling:option_b_head` (`run_dir`, `checkpoint`, `crossfit_folds`, `device`, `covariates`) | A Stage-3 model's tabular head alone (no text, no learned columns) on the true covariates |

```bash
for kind in documented engineered; do
  python -m oci.evaluation.sealed ceiling --tier validation \
    --methods benchmarks/sealed_ceiling_${kind}_methods.json \
    --compare artifacts/heldout_eval/validation/pool5000/results.json
done
```

`--only` predicts the named methods without scoring (rerun without it to
score); predictions resume like `predict`. The results file records the
SHA-256 of every true-covariate table read, and each comparison is written as
`comparison_<run_kind>.md` and `.json` beside it: on primary cells per arm,
per context size, per generator, and per generator and size, and for each
secondary cell per arm, the notes and covariate means and their paired
difference with a cluster-bootstrap interval.
