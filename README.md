# Oncology Causal Inference (OCI)

**For patients with a given clinical history, how much would the chance of
response change if they received treatment B instead of A?**

OCI is a research project that studies questions like this using oncology
electronic health records. It includes [causal foundation models](#how-the-causal-foundation-model-works)
that learn across studies and a [text discovery workflow](#how-it-works) that
identifies and measures clinical characteristics in notes.

## How the causal foundation model works

[**Watch the narrated walkthrough** (2 min 37 s, captioned MP4)](docs/media/foundation-model.mp4?raw=true)
· [Read the transcript](docs/media/foundation-model-transcript.md)
· [Training guide](#develop-the-foundation-model-priors-in-rounds)
· [Evaluation guide](#evaluate-the-causal-foundation-models)

Imagine a patient who received A and responded by six months. Would they also
have responded under B? Their chart records only the outcome under A.
In a simulated study, we know each patient's **probability of response under
both treatments**. We can use those probabilities to teach a model how to
make the comparison across many different studies.

![Training uses a simulator to check predictions under A and B and update the model. In a new cohort, the trained model estimates 40% under A and 52% under B, a difference of 12 percentage points. All numbers are illustrative.](docs/media/foundation-model.svg)

### What happens in one training study?

1. **Draw a study.** A program specifies how patient characteristics affect
   treatment choice and outcomes. For example, disease severity might influence
   both which treatment a patient receives and whether they respond. A biomarker
   might change the benefit of B relative to A. The [program library](docs/prior_rounds.md#the-program-language)
   defines which scenarios the model encounters and how often. This distribution
   is the model's *prior*. The library stays fixed during a training round.
2. **Give the model a cohort.** For a group of patients called the *context*,
   the model sees pretreatment records, the treatment each person received,
   and the observed outcome. For the patient whose response it must predict,
   the model sees only the pretreatment record.
3. **Estimate both probabilities.** The model fits regressions within the
   cohort to predict treatment choice and outcome. It then looks for patterns
   in the prediction errors. For example, did patients who unexpectedly
   received B respond more often than predicted? Did that pattern vary with
   the biomarker? A neural network weighs evidence across patients and
   features to refine the estimates for A and B.
4. **Check the answers and learn.** In the training example above, the model
   estimates a 5 percentage point advantage for B. The simulator specifies
   10 points. Errors in the two probabilities and their difference help update
   the network. Training repeats across many studies.

### How do tables and clinical notes enter the model?

The [tabular model](docs/tabular_pfn.md) learns from patient tables with
different columns, missing values, and study sizes. In Round 1, each tabular
study supplies 80 to 20,000 context patients. The model estimates both
probabilities for 128 additional patients.

The [multimodal model](docs/longitudinal_model.md) starts with the trained
tabular model. A language model converts passages from clinical notes into
numerical features. A second network learns patterns over time across notes,
labs, vital signs, visits, and patient-reported symptoms. For example, two
patients with the same latest lab value may have very different trends.
The network adds 32 learned columns to the patient table. Training mixes
studies with patient histories and studies with tables alone.

### What does a prediction mean in a new cohort?

OCI uses a [prior-data fitted network (PFN)](https://arxiv.org/abs/2112.10510).
The network learns across studies which patterns to look for. In a new cohort,
the model fits the regressions to that cohort's data while the trained network
weights stay fixed. This use of the cohort as context is called **in-context
learning**.

In the fictional example above, **52% under B minus 40% under A gives +12
percentage points**. This is the estimated conditional average treatment
effect (CATE) for patients with this profile. An individual patient's outcome
remains uncertain. A causal interpretation requires a well-defined comparison,
both treatments represented among similar patients, and adequate measurement
and adjustment for common causes of treatment choice and outcome.

The experimental multi-outcome presets train each model on binary, continuous
and time-to-event outcomes. For [continuous outcomes](docs/continuous_training_and_validation.md),
the effect is a difference in means, measured in the original units. For
time-to-event studies, the model estimates [restricted mean survival time
(RMST)](docs/rmst_training_and_validation.md) under each treatment. At a
one-year horizon, a prediction of 290 days under B and 270 under A means an
estimated gain of 20 days in the first year for patients with this profile.
The treatment effect can change over time. To estimate remaining time after
early censoring, the model uses a Cox approximation as one input. For this
one-year prediction, use `--outcome-type rmst --horizon-days 365`.

[Patient-level intervals](docs/patient_intervals.md) estimate how much each
arm prediction and their difference vary when the context patients are
resampled. Add `--ci-resamples 1000` to either PFN prediction command.
The [survival curve pilot](docs/survival_curve_pilot.md) also reports these
intervals at user-selected times through five years. Model bias can lead to
poor coverage even when the estimates look precise.

The [joint training comparison](docs/joint_survival_comparison.md) tests
how learning those curves affects binary and continuous prediction in the
same model. It includes a worked example using one checkpoint for all three
types of study.

### How do we know what transfers?

Separately designed simulations test whether the model
can identify who benefits more and estimate **how much** they benefit. A
model can get the ordering right while consistently underestimating the
differences. Results from each [training round](docs/prior_rounds.md) guide
the next mix of studies. A separate set of results stays sealed for a final
assessment. Accuracy in real patient populations remains an open question.

## Key ideas

- A **confounder** is a pretreatment characteristic that influences both which
  treatment a patient receives and the outcome. Comparisons must adjust for it.
- An **effect modifier** is a pretreatment characteristic that changes how much a
  patient benefits from treatment. A variable can be both.
- The **average treatment effect (ATE)** is the expected outcome difference if
  everyone received the treatment versus the comparator. The **conditional
  average treatment effect (CATE)** is the same difference for patients with
  given characteristics; OCI reports one estimated CATE per patient. For binary
  outcomes both are risk differences.

Other terms are defined in the [glossary](docs/glossary.md).

## How it works

OCI's **text discovery workflow** finds candidate characteristics in notes,
turns them into patient-level measurements, and estimates treatment effects.
You can also supply the variables yourself. Use [explicit-only extraction](#extract-supplied-variables-without-stage-1)
for variables still in text, or [tabular mode](#analyze-pre-structured-tabular-data-without-an-llm)
for columns that are already measured.

1. **Stage 1: find evidence in text.** Up to ten independent text models
   (lexical, neural, embedding, and topic models) point to passages associated
   with treatment, outcome, or variation in the treatment effect. Eight run by
   default. Their evidence is frozen in a handoff.
2. **Stage 2: define and measure variables.** An interpretation LLM reads the
   evidence, names candidate clinical variables, and defines each as one or
   more variables with a closed answer format (a number in one unit, or one
   label from a fixed list, each label defined by its meaning and the
   statements that establish it), then merges variables that measure the same
   attribute into shared definitions. An extraction LLM measures every
   variable from every patient's record. Each cell is a value, not documented,
   documented as unknown (the record states that the value is unknown,
   pending, not assessed, or equivocal), or an extraction failure, and the
   three non-value states are encoded and reported separately. Definitions are
   refined, values harmonized, and uninformative candidates removed.
3. **Stage 2: select and estimate.** Predictive models choose which variables
   to adjust for. Effect modifiers are selected by pre-specified tests: each
   candidate gets an R-learner projection test and an AIPW projection test of
   the risk-difference effect and an adjusted interaction test on the
   odds-ratio scale, combined by a Cauchy combination, with Benjamini–Hochberg
   control across candidates. A causal forest, a penalized interaction model
   (which penalizes the confounders but not the selected modifiers' terms),
   and a DINA model (Gao and Hastie's difference-in-natural-parameters model,
   which for binary outcomes estimates a conditional log odds ratio) are all
   fitted, and their average predicts effects for held-out patients. A doubly
   robust (AIPW) estimator gives the ATE, and each fold's selected modifiers
   are re-tested on its held-out patients for reporting. The alternative
   `balanced_evidence` rule instead chooses the number of modifiers and one
   model by nested validation.

Everything runs within outer cross-validation folds, so each patient's
prediction comes from a pipeline that never saw that patient's outcome. All
supplied text is assumed to be pretreatment (see
[Pretreatment text](#pretreatment-text)). Variable roles are modeling
decisions, not proof of causal structure; causal interpretation still requires
no unmeasured confounding, adequate overlap, and accurate measurement. See
[How OCI works](docs/how_it_works.md) for the full walkthrough.

## Installation

Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/) are required:

```bash
git clone https://github.com/kenlkehl/onc-causal-inference.git
cd onc-causal-inference
uv sync --frozen
```

Stage 1 is designed for NVIDIA CUDA GPUs. Text-based Stage 2 talks to OpenAI-compatible LLM
servers, which can be servers you already run or vLLM pools that OCI starts and
stops. For OCI-managed vLLM servers, install the `local-llm` extra and configure
the CUDA libraries:

```bash
uv sync --frozen --extra local-llm
.venv/bin/python scripts/configure_local_cuda.py
```

The host must provide a compatible NVIDIA driver. `pip install -e .` (with extras
from [pyproject.toml](pyproject.toml)) also works. See [Serving](docs/serving.md)
for hardware setup, model caching, ports, and troubleshooting.
Tabular mode runs the numerical learners on CPUs and needs no LLM server or
`local-llm` extra.

## Run your own cohort

The input is a CSV or Parquet file with one row per patient (or treatment
decision):

| Column (default name) | Content |
|---|---|
| `patient_id` | Unique identifier |
| `clinical_text` | The patient's pretreatment clinical record, or built by OCI from dated notes ([Pretreatment text](#pretreatment-text)) |
| `treatment_indicator` | Treatment, coded 0/1 |
| `outcome_indicator` | Outcome, binary 0/1 or continuous |

Copy the example configuration **inside `example_configs/`**, because relative
paths resolve against the configuration file's directory:

```bash
cp example_configs/research_all_evidence_multi_model.json example_configs/my_run.json
```

Edit the dataset and output paths, column names, `science.clinical_question`,
`science.outcome_type`, and `run.devices`. Point `stage2.endpoint` (interpretation
LLM) and `stage2.extraction_llm.endpoint` (extraction LLM) at your servers,
including the `/v1` suffix; both may be the same server. Leave the model IDs empty
to use the single model a server advertises. Multiple extraction servers can
use capacity-weighted routing; explicitly selected model variants are supported
with `stage2.extraction_llm.allow_model_variants` and per-server model IDs
([Serving](docs/serving.md#several-extraction-servers)). Then run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
uv run python scripts/run_all_evidence.py --config example_configs/my_run.json
```

The example sets propensity eligibility bounds of 0.1 to 0.9 and enables
matched-batch evidence; review these before adapting it. Pre-selection
measurement consolidation, which merges extracted variables that record the
same measurement, is on by default for all-evidence runs. Useful options:

| Option | Effect |
|---|---|
| `--status` | Print the run's `progress.json` and exit |
| `--stage1-only` | Run Stage 1 through the handoff and stop |
| `--architectures bow_nuisance,tfidf_topics` | Run only the named Stage 1 architectures (`all` runs all ten); the choice is fixed for the output directory |
| `--set KEY=VALUE` | Override any configuration value, for example `--set stage2.workers=16` |

All 29 flags and every configuration key are listed in
[Configuration](docs/configuration.md).

### Pretreatment text

OCI assumes that every word of the patient text was documented before the
treatment decision. It cannot verify this for a single text column, and text
written later breaks the analysis in two ways:

- **Post-treatment information biases the estimates.** Response, toxicity, or
  anything else the treatment caused is a consequence of treatment, not a
  reason for it. Adjusting for it, or letting it define subgroups, biases the
  ATE and the CATEs.
- **Direct treatment proxies break overlap.** An order, a consent, or a plan
  that names the regimen predicts treatment almost perfectly, so propensities
  approach 0 or 1 and few patients remain comparable.

In practice:

- Include only notes dated before the index date (the treatment decision or
  treatment start).
- Decide deliberately about notes written on the index day. They often record
  the decision itself or the first administration, so OCI leaves them out by
  default.
- Review the retained notes anyway. Notes dated before the index date can still
  contain plan statements ("will start carboplatin and pemetrexed") or
  copied-forward text that names the intended treatment, and date filtering
  does not remove them.

When each note has a date, OCI can apply the date rule itself. Supply a notes
table with one row per note and a `notes` block; `dataset` then holds one row
per patient with an index date column and no text column, and `columns.text`
names the text column that OCI builds:

```json
"dataset": "cohort.csv",
"columns": {"unit_id": "patient_id", "text": "clinical_text", "treatment": "treatment_indicator", "outcome": "outcome_indicator"},
"notes": {
  "path": "notes.parquet",
  "columns": {"unit_id": "patient_id", "date": "note_date", "text": "note_text", "note_type": null},
  "index_date_column": "index_date",
  "include_index_date": false
}
```

OCI keeps each patient's notes dated strictly before the index day, orders
them by date, starts each with a header such as
`[Note 3 of 7 · 42 days before index date]` (never a calendar date), and writes
the cohort with the derived text to `OUTPUT_DIR/input/analysis_cohort.parquet`.
Next to it, `pretreatment_notes_manifest.json` counts the notes kept and
dropped, by reason, and `pretreatment_notes_audit.csv` gives the counts per
patient. Every step of the run reads the derived file. A resumed run reuses it
unchanged and stops if the notes table, the cohort file, or the `notes` settings
differ from the ones it was built from. All keys and rules are in
[Configuration](docs/configuration.md#notes).

## Run a bundled synthetic cohort

`run_synthetic.sh` runs both stages on one of the two bundled synthetic
non-small-cell lung cancer cohorts (1,000 patients each, with known effects):

```bash
./run_synthetic.sh one_conf_one_mod                    # one confounder, one modifier
./run_synthetic.sh five_conf_five_mod /path/to/output  # five of each, explicit output directory
```

`PRESET` selects the serving setup:

| Preset | Stage 2 servers |
|---|---|
| `external` (default) | Servers you already run: interpretation LLM at `http://127.0.0.1:8010/v1`, extraction LLM at `http://127.0.0.1:8020/v1` |
| `h100x8` | OCI starts and stops vLLM pools on eight 80 GB H100 GPUs |
| `rtxpro6000x8` | OCI starts and stops vLLM pools on eight 96 GB RTX PRO 6000 GPUs |
| `dgx_station_gb300` | OCI starts and stops one vLLM server on a DGX Station's GB300 GPU (physical GPU 1 in PCI order) |

```bash
PRESET=rtxpro6000x8 ./run_synthetic.sh five_conf_five_mod /path/to/output
```

Environment variables override preset values, for example `STAGE2_ENDPOINT`,
`STAGE2_EXTRACTION_ENDPOINT`, `STAGE2_WORKERS`, `STAGE1_ARCHITECTURES`, and
`DISABLE_HTR=1`; extra arguments after the output directory pass through to the
workflow. Without an output directory, results go to
`artifacts/research_all_evidence/<cohort>_nsclc_full` (or
`<cohort>_nsclc_<preset>_full` for a managed preset). See
[Configuration](docs/configuration.md#the-synthetic-launcher-run_syntheticsh) and
[Serving](docs/serving.md#hardware-presets).
`./run_synthetic.sh CONFIG.json` instead runs the cohort of a workflow
configuration file with the preset's serving settings and the detected
devices.

Synthetic notes never mention treatment or outcome, so one corpus serves many
data-generating processes. `python -m synthetic_data.cli reequation` recomputes
treatment and outcome over a cohort's true characteristics for a scenario
(instruments, prognostic-only variables, dual roles, modifier main effects,
nonlinear terms, unmeasured confounders) without an LLM, copying the text
unchanged; it refuses cohorts with post-treatment notes. Factors that change the
text are generator options: correlated covariates, MCAR or MNAR documentation,
post-treatment dated notes, and near-duplicate proxies. See
[Synthetic data](docs/synthetic_data.md#re-equation).

`python -m synthetic_data.cli rich-records` generates long multi-note training
records for the causal foundation models under the record realism contract
([`record_realism_targets_2026-12-11.md`](docs/design_notes/record_realism_targets_2026-12-11.md)):
one cohort per training-split question of the bundled design bank, about 38
notes and 12,700 words per patient at the median (primary care, oncology,
nursing, social work, telephone and portal, emergency, inpatient, and reports),
notes composed of writer-written narrative, copied-forward history, and
imported tables and templates, the four structured record modalities, a
documented-column table under the contract's column names, and latent truth
in a separate oracle directory. It is an independent implementation of the
contract the held-out benchmark also implements, with its own writer family
(gpt-oss, Nemotron, Gemma or Qwen on an OpenAI-compatible server). The
[Stream C production recipe](docs/design_notes/stream_c_documentation.md) uses
80 cohorts from 500 to 25,000 patients, mixed writers and one to five years
of simulated history. The [eight-B200 setup](docs/design_notes/stream_c_documentation.md#eight-gpu-b200-generation)
uses four client processes with 1,536 chart workers in total and up to
256 concurrent sequences per GPU. Run
`python scripts/report_stream_c_b200.py` through the forwarded ports to check
throughput, queue depth and KV cache use during generation.

Training varies how much of a chart the PFN sees, and
paired validation tests additional documentation shifts. `plan` profiles simulated records without a writer, `generate`
renders a resumable corpus (`--fake-writer` for dry runs) and writes its
manifest only when QC dropped at most 10% of each cohort's patients, and
`report` summarizes the manifest. See
[Synthetic data](docs/synthetic_data.md#rich-multi-note-training-records).
`python -m oci.longitudinal.rich_cache prepare` encodes such a corpus once for
Stage-3 training (Stream C), with every 64-token note chunk, per-note
provenance, and each patient's structured events, and never opens its oracle
directory; see
[Longitudinal causal model](docs/longitudinal_model.md).

## Choose where to enter the workflow

| Mode | What you supply | What OCI runs |
|---|---|---|
| Full all-evidence | Pretreatment text, treatment, outcome | Stage 1 discovery, LLM definition/extraction, variable selection, estimation |
| `explicit_only` / `--explicit-only` | Text plus variables, extraction ontologies, and causal roles | LLM extraction of the supplied variables, downstream estimation and diagnostics |
| `tabular` / `--tabular-only` | Measured covariate columns, types, and causal roles | Nuisance learning, the effect-estimator ensemble, and diagnostics |

Both supplied-variable paths create their own nested folds and fix the declared
roles. Use a separate output directory for each analysis.

### Extract supplied variables without Stage 1

Use `--explicit-only` (or `"run": {"mode": "explicit_only"}`) to extract
investigator-specified variables and run the existing Stage 2 estimation and
diagnostics without an evidence handoff or Stage 1 models:

```bash
uv run python scripts/run_all_evidence.py --config example_configs/research_explicit_only.json
```

Set the cohort and model endpoints, and supply complete ontologies in
`stage2.explicit_features`. Their definitions and causal roles remain fixed.
The first run saves nested folds and the input identity; subsequent runs reuse
them. See [explicit-only configuration](docs/configuration.md#explicit-only-workflow)
for preflight, resume, and the example schema.

### Analyze pre-structured tabular data without an LLM

Use `--tabular-only` (or `"run": {"mode": "tabular"}`) with a CSV or Parquet
table containing patient ID, binary treatment, outcome, and measured
pretreatment covariates:

```bash
uv run python scripts/run_all_evidence.py --config example_configs/research_tabular.json
```

Edit the example's dataset path, column names, and `tabular.features`. Each
feature declares its column, value type, categories when applicable, and
`confounder` and/or `effect_modifier` roles. No text column, extraction
ontology, model endpoint, or LLM is needed.

This path skips discovery, extraction, and variable selection. It retains
inner cross-fitted nuisance learning (Super Learner by default), outer held-out
effect predictions, the final estimator ensemble, ATE/ATO estimation, and
the existing diagnostics. Rerunning validates the frozen inputs and reuses
compatible fits; changing numerical model settings refits affected estimates.
See [tabular configuration](docs/configuration.md#tabular-workflow) for the
schema, missing values, preflight, and outputs.

### Estimate effects with HTR models alone

`scripts/run_standalone_htr.py` fits HTR models per outer fold, without an
LLM, handoff, or Stage 2, and writes cross-fitted held-out `tau`, `e`, and
`m`, an oracle-free summary, and (with `--evaluate`, on synthetic data) an
oracle comparison. The default method, `two_stage`, runs Stage 1's
`htr_neural` training: cross-fitted HTR nuisance networks, then HTR effect
networks. For a binary outcome the effect networks use DINA against the HTR
nuisances (propensity and per-arm outcome heads on one network, or a
single-head network for each with `--set run.nuisance_networks=separate`);
`--dina-nuisances bow` keeps Stage 1's bag-of-words DINA nuisances.
As in Stage 1, the chunk encoder is first pretrained on the
masked-language-model task, once per outer fold on its training text
(`--set stage1_htr.mlm_epochs=0` turns this off).
`--method joint` instead trains one network with propensity, outcome, and
effect heads:

```bash
uv run python scripts/run_standalone_htr.py run --dataset DATA.parquet --out OUT \
  --seed 101 --devices cuda:0,cuda:1 --jobs-per-device 3 --evaluate
```

See [Standalone HTR](docs/standalone_htr.md).

## Resume, inspect, or rerun selection

The output directory is the checkpoint. **Rerunning the same command resumes an
interrupted run**; completed work is reused. The directory holds the resolved
settings (`run_config.json`), `progress.json`, and `logs/workflow.log`. A
resumed run whose LLM servers are down at startup continues its non-LLM work
and checks the servers before its first LLM request, provided the same
endpoints previously served the same models
([Serving](docs/serving.md#external-openai-compatible-servers)).

```bash
# Relaunch Stage 2 from the run's resolved settings
uv run python scripts/run_all_evidence.py --config /path/to/output/run_config.json --stage2-only

# Check what Stage 2 would reuse, without writing anything
uv run python scripts/run_all_evidence.py --config /path/to/output/run_config.json --stage2-only --preflight-only

# Recompute selection and estimation after a completed Stage 2, reusing extractions
uv run python scripts/run_all_evidence.py --config /path/to/output/run_config.json --stage2-only --stage2-reselect
```

For tabular runs, use the first two commands. Roles are fixed, so
`--stage2-reselect` is not applicable; an ordinary rerun checks estimation
checkpoints even after completion.

Reselection archives the previous selection and estimates under
`stage2/reselection_archives/` and reuses the frozen definitions and extracted
measurements; it repeats no Stage 1 modeling. Under the default
`orthogonal_tests` modifier rule, changing `stage2.estimation_trees` or the
interaction model's selected-modifier penalty settings
(`modifier_selection.unpenalized_selected_interactions` and
`unpenalized_events_per_parameter`) needs no reselection: the selection and its
stored nuisance models are reused and only the final estimation is refitted. For the synthetic launcher, use
`STAGE2_ONLY=1` (with `STAGE2_RESELECT=1` or `OCI_PREFLIGHT_ONLY=1` as needed).
Changing data, definitions, or scientific settings can invalidate checkpoints;
use a separate output directory for a different study. Details are in
[Configuration](docs/configuration.md#checkpoints-and-resuming).

## Outputs and how to read them

| Path in the output directory | Contents |
|---|---|
| `input/pretreatment_notes_manifest.json`, `input/pretreatment_notes_audit.csv` | With dated notes: notes kept and dropped by reason, overall and per patient |
| `handoff/evidence.jsonl` | Frozen Stage 1 evidence passed to Stage 2 |
| `stage2/explicit_inputs.json` or `stage2/tabular_inputs.json` | Supplied-variable modes: frozen input identity and nested splits |
| `stage2/measurements.csv` | Tabular mode: normalized supplied covariate values |
| `stage2/outer_NNN/final_definitions.json` | Each outer fold's retained variables, roles, definitions, each modifier's test evidence, and the final estimator |
| `stage2/outer_NNN/selection/modifier_tests.json` | Every candidate's modifier tests, combined p- and q-values, selection, and labels |
| `stage2/outer_NNN/selection/modifier_count/selection.json` | Summary of the modifier selection and the estimator policy |
| `stage2/outer_NNN/estimation/diagnostics.json` | Model fit, nuisance calibration, overlap, and fold ATE |
| `stage2/cross_fitted_predictions.csv` | One held-out prediction per patient |
| `stage2/causal_estimate.json` | Co-primary ATE and ATO (per fold and pooled), their E-values and robustness values, overlap-flag counts, and a diagnostics summary |
| `stage2/heterogeneity_diagnostics.json` | Heterogeneity, overlap, and balance diagnostics, the outer-fold confirmation of the selected modifiers, and the sensitivity to unmeasured confounding |
| `stage2/posthoc_oracle_ite_metrics.json` | Comparison with true effects (synthetic data only) |

**Per-patient columns** in `cross_fitted_predictions.csv`:

- `estimated_cate` is the patient's predicted treatment effect (a risk
  difference for binary outcomes): by default the unweighted mean of the causal
  forest, the penalized interaction model, and, for binary outcomes, DINA.
  Their individual predictions are in `estimated_cate_causal_forest`,
  `estimated_cate_linear_interactions`, and `estimated_cate_dina`.
- `estimated_cate_standard_error`, `estimated_cate_lower_95`, and
  `estimated_cate_upper_95` are empty under the default ensemble, because the
  forest's standard error does not describe the average; the forest's own
  interval is in `estimated_cate_causal_forest_lower_95`,
  `estimated_cate_causal_forest_upper_95`, and
  `estimated_cate_causal_forest_standard_error`. When a single causal forest is
  the final model, the forest fills the three main interval columns. No
  per-patient interval is reported for the ensemble, because no available
  interval accounts for variable discovery, extraction, and selection; the GATES
  group effects and the per-modifier held-out effect sizes below are the honest
  uncertainty statements.
- `propensity`, `mu0`, and `mu1` are the nuisance predictions: the probability of
  treatment and the expected outcome under comparator and under treatment, from
  separate cross-fitted nuisance models, by default super learners that stack an
  elastic net, gradient boosting, and a random forest. For held-out patients they
  average the inner-fold models after calibrating each model on its own
  validation patients (the propensity and, for binary outcomes, `mu0` and
  `mu1`). They are not the effect
  model's predictions, so `mu1 − mu0` need not equal `estimated_cate`.
- `aipw_score` is the patient's augmented inverse-probability-weighted score,
  built from the observed outcome and the nuisance predictions.
- `effect_eligible` is false for patients outside the propensity bounds, if set;
  those patients have no `estimated_cate` or `aipw_score`.
- `outside_overlap` is true when the patient's final held-out `propensity` lies
  outside `stage2.overlap_flag_bounds` (default 0.05 to 0.95). It is a reporting
  flag only: it never removes patients or changes any estimate.

**Co-primary estimands.** `causal_estimate.json` reports two treatment effects
side by side under `co_primary_estimands`, per fold and pooled, each with a
standard error, a 95% interval, and a plain-language description of its target
population:

- **ATE** (`ate`): the clipped AIPW average treatment effect over all
  effect-eligible patients, the mean of `aipw_score` with standard error
  `sd(aipw_score)/√n`.
- **ATO** (`ato`): the overlap-weighted average treatment effect, which weights
  each patient by `e(1 − e)` and so targets patients in clinical equipoise, who
  could plausibly have received either treatment.

Choose the lead estimand before looking at results and record it in
`stage2.lead_estimand` (`"ate"` by default, or `"ato"`); it changes only the
order and labels, never the computation. The ATE answers "what if everyone
eligible were treated"; the ATO answers it for the patients in whom both
treatments are used and is more stable when propensities are extreme. A large
gap between them (`ate_minus_ato`) means the effect differs between those
populations or the ATE leans on patients with extreme propensities; with the
trimming curve and the clip sensitivity it is a secondary sensitivity
analysis. The ATE is also repeated at the top level as `ate`. It is a separate
estimate from `mean_estimated_cate`, the mean of the model's predictions: an
effect model can predict nearly constant effects while the AIPW ATE is clearly
nonzero, or the reverse.

**Sensitivity to unmeasured confounding** (`unmeasured_confounding_sensitivity`
in `heterogeneity_diagnostics.json`, summarized next to the co-primary
estimands in `causal_estimate.json`) asks how strong a confounder missing from
the extracted variables would have to be to change the conclusion, for both
the ATE and the ATO, per fold and pooled. It is reporting only.

- **E-value**: the minimum risk-ratio association that an unmeasured
  confounder would need with both treatment and outcome, beyond the measured
  variables, to explain the estimate away (VanderWeele and Ding 2017), with the
  E-value of the confidence limit closest to the null (1 when the interval
  includes it). For binary outcomes it is computed for the causal risk ratio
  that corresponds to the reported risk difference; for continuous outcomes it
  uses an approximate conversion of the standardized mean difference.
- **Robustness value** (`robustness_value`, and `robustness_value_confidence`
  for the 95% confidence bound): the share of the outcome's residual variation
  and of the treatment-weight variation (as partial R²) that confounders would
  need to explain to reduce the effect to zero, from omitted-variable-bias
  bounds that assume the most adversarial correlation and are therefore
  conservative (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis; Cinelli and
  Hazlett 2020). A table of bounds over a grid of confounding strengths is
  included.
- **Benchmarks**: each fold refits its nuisance models (as elastic nets)
  without each of its five most important discovered variables
  (`stage2.sensitivity.benchmark_groups`; 0 disables) and reports where a
  confounder as strong as that variable would move the ATE bounds. An
  unmeasured confounder may be weaker or stronger than any measured one.

Measurement error in extracted confounders acts like partial unmeasured
confounding, which these analyses also cover. Formulas, interpretation, and the
full references are in
[Sensitivity to unmeasured confounding](docs/stage2_selection.md#sensitivity-to-unmeasured-confounding).

**Modifier confirmation** (`modifier_confirmation` in
`heterogeneity_diagnostics.json`, summarized in `causal_estimate.json`)
re-tests each fold's selected modifiers on that fold's held-out patients and
reports how many were confirmed (held-out q-value at most `q`, 0.10 by
default), with each modifier's held-out effect size (the change in absolute
benefit per unit, per level, or per training SD, with 95% intervals). Across
folds, variables are grouped into concepts by name and definition similarity;
each concept's held-out p-values are aggregated across folds
(Meinshausen–Meier–Bühlmann) with Benjamini–Hochberg across concepts, and
matched effects are pooled with a heterogeneity statistic. The training-row
p-values in `modifier_tests.json` are screening values, optimistic because the
candidates were found in the same patients; the held-out confirmation is the
inferential result. Confirmation is reporting only and never changes selection
or estimation.

**Heterogeneity diagnostics** ask whether the CATE predictions capture real
differences, using only held-out data:

- **BLP `beta2`**: the slope of the AIPW scores on the predicted CATEs. Near 1
  means well-scaled predictions; near 0 means no detectable heterogeneity; a
  small one-sided p-value supports real heterogeneity.
- **GATES**: the average effect in each fifth of patients ranked by predicted
  CATE, next to the group's mean predicted CATE, with a calibration slope of
  the group effects on those means. An increasing pattern supports the ranking.
- **RATE (AUTOC, Qini)**: how much better than average the top-ranked patients
  do. Positive values with intervals above 0 indicate useful prioritization.
- **ATO**: the effect among patients who could plausibly receive either
  treatment. A large gap from the ATE signals dependence on extreme propensities.
- **Trimming curve**: the ATE after excluding patients with propensities near 0
  or 1. A flat curve is reassuring.
- **Balance**: after propensity weighting, each variable's mean should be similar
  in both arms; a weighted standardized mean difference above 0.1 flags a
  variable the propensity model does not balance.
- **CATE variance decomposition**: how much of the predicted CATE spread a linear
  projection attributes to baseline risk (the prognostic score), to the selected
  modifiers, to both, or to neither. Descriptive, not causal.

The pooled BLP `beta2` with its one-sided p-value is the pre-specified primary
heterogeneity test (`primary_heterogeneity_test` in `causal_estimate.json`);
GATES and RATE are secondary, and CLAN, the variance decomposition, and the
modifier confirmation are descriptive. No diagnostic is used for selection.
Per-fold results use about 200 held-out patients each and are low-powered, and
all results rest on a single random outer split (repeated splitting would
require rerunning the pipeline).

Read these with nuisance calibration, overlap, and fold-to-fold variability. See
[Stage 2 selection](docs/stage2_selection.md#heterogeneity-and-overlap-diagnostics)
for definitions and caveats. For synthetic data, oracle comparisons are computed
only after all predictions are frozen; oracle truth never guides selection.

To evaluate each frozen Stage 1 architecture against synthetic truth without
refitting:

```bash
uv run oci-evaluate-stage1 --run-dir /path/to/output --architectures all
```

It scores the embedding directions handed to Stage 2, compares lexical recall
of each true variable with a random-chunk null (`--null-draws`, 200 by
default), reports each architecture's Stage 1 wall time, and writes JSON and
CSV results to `/path/to/output/evaluation/stage1/`; see
[Stage 1 architectures](docs/stage1_architectures.md#oracle-safe-evaluation).

To credit each Stage 2 variable to the Stage 1 architectures whose evidence
supported it (any-source and sole-source counts per fold), and, for synthetic
cohorts, to measure which true variables the selected variables recover by
held-out R², run `oci-evaluate-attribution`. To see what Stage 2 loses without
an architecture, `scripts/ablate_stage1_architectures.py prepare` writes one
leave-one-architecture-out handoff and launcher configuration per architecture
(it starts no LLM requests), and `compare` reads the finished reruns:

```bash
uv run oci-evaluate-attribution --run-dir /path/to/output --oracle
python scripts/ablate_stage1_architectures.py prepare --run-dir /path/to/output --out /path/to/ablations
python scripts/ablate_stage1_architectures.py compare --run-dir /path/to/output --ablation-dir /path/to/ablations
```

See [Stage 1 architectures](docs/stage1_architectures.md#attribution-and-ablation).

To benchmark OCI across synthetic scenarios (instruments and prognostic-only
variables, dual-role variables, nonlinear effects, an unmeasured confounder,
MNAR documentation, and post-treatment notes), `scripts/benchmark.py` builds one
cohort per scenario, sample size, and seed from `benchmarks/scenarios.json`,
writes one workflow configuration per cohort (it launches no run), and compares
the finished runs with the oracle columns: ATE and ATO coverage, CATE RMSE
against a constant-ATE baseline, GATES coverage, an oracle-covariate ceiling
refitted through Stage 2's own final estimation, role-wise selection, and the
sensitivity and leak checks. Tune only on development seeds; confirmatory seeds
need `--confirmatory` and are logged in `benchmarks/confirmatory_ledger.jsonl`:

```bash
python scripts/benchmark.py materialize --scenarios S0,S1 --source /path/to/source_cohort --out /path/to/bench
python scripts/benchmark.py configs --base /path/to/config.json --out /path/to/bench
python scripts/benchmark.py aggregate --out /path/to/bench
```

`run_benchmark.sh` runs all of it on one machine, named by a hardware preset:
it writes the LLM text the selected cells need (an expansion of the source
cohort for cells larger than it, and the S5 and S6 corpora) on a vLLM pool it
starts and stops, builds the cohorts and configurations, runs each cell in
turn, and aggregates. Rerun the same command to resume:

```bash
./run_benchmark.sh rtxpro6000x8 /path/to/bench --scenarios S0 --sizes 1000 --seeds 101
./run_benchmark.sh dgx_station_gb300 /path/to/bench --plan   # what would run, and what is done
./run_benchmark.sh dgx_station_gb300 /path/to/bench --llm-url http://localhost:8000/v1  # a running vLLM server
```

See [Benchmarks](docs/benchmarks.md).

## Plan a sample size for modifier discovery

Before collecting a cohort, the sample-size calculator in
`sample_size_calculator/` estimates how many patients a binary-outcome study
needs to discover its effect modifiers. Describe the variables (counts of
confounders, modifiers, dual-role, and noise variables, and their strengths),
the untreated outcome risk, and the success criterion (the sensitivity and the
false positive rate a study must achieve). The calculator then simulates
repeated studies at each sample size and reports how often a modifier
selector succeeds: Stage 2's own orthogonal modifier tests, or a lasso for the
effect scale (a penalized DINA fit on the log odds ratio scale, Zhao's
residual lasso on the risk-difference scale). It is a local web dashboard with
an R simulation engine. It needs Python 3.9+, R, and the R packages `glmnet`
and `jsonlite`; the orthogonal-tests selector also needs the OCI environment:

```bash
Rscript -e 'install.packages(c("glmnet", "jsonlite"), repos="https://cloud.r-project.org")'
./run_sample_size_calculator.sh            # dashboard at http://127.0.0.1:8765
PYTHON=.venv/bin/python ./run_sample_size_calculator.sh   # with the orthogonal-tests selector
./run_sample_size_calculator.sh --config sample_size_calculator/configs/pilot-v2.json --output /tmp/pilot
```

Its covariates are measured exactly and its nuisances are simpler than Stage
2's, so its answer is a planning guide, not a prediction of OCI's results;
text discovery and extraction error raise the sample size needed.
Run pilots first; a planning grid gives a provisional size that still needs
an independent confirmation. See
[Sample-size calculator](docs/sample_size_calculator.md).

## Predict with a trained multimodal PFN

Give the model a **context** cohort with observed treatments and outcomes
and a **query** cohort with pretreatment records. For a binary outcome it
estimates each query patient's risk under both treatments and the difference
between them.
Point `--run-dir` at a completed Stage 3 run.

```bash
python -m oci.longitudinal.multimodal_pfn predict \
  --run-dir artifacts/MultimodalTabularPFN \
  --context labeled_patients.parquet --queries new_patients.parquet \
  --output predictions.parquet --device cuda --low-memory
```

`--low-memory` keeps large note embeddings and intermediate patient representations
in system RAM. Every query still uses the full context cohort. This can save
substantial GPU memory at the cost of more host memory and a longer run.
See [input columns, outputs, and memory tuning](docs/longitudinal_model.md#predict-with-a-stage-3-multimodal-pfn).

## Evaluate the causal foundation models

`python -m oci.evaluation.sealed` scores the in-context causal foundation
models (`SparseTabularCausalPFN` and `MultimodalTabularPFN`) and classical
baselines (arm means, AIPW, T-, R-, and DR-learners, a causal forest) on
exported cohorts with equal cohort weights and cluster-bootstrap intervals. The
baselines run on a label-free featurizer of the notes and structured modalities (`TextStreamFeaturizer`)
and, as a second suite, on `ExplicitMultimodalFeaturizer`
(`multimodal_presence_2026-12-09`); the primary comparator is
`causal_forest_explicit`. Their context-only preprocessing keeps the missingness
indicator of a column that is constant where observed, and its version is part of
each suite's recorded identity. Their settings are tuned on the validation tier from a
grid declared in advance (`scripts/tune_cate_baselines.py`); the bundled
settings files are marked interim, and a sealed test tier refuses them until
tuning replaces them. A sealed run refuses to start until its pre-registration's
machine-readable Part B records SHA-256s matching what it scores, and `unseal`
refuses if the pre-registration has changed since. Intervals resample patient
worlds, so the three corpora derived from a `longitudinal` corpus count as one
cluster with it. `heldout_bench/` generates those cohorts across four modality
generators (`longitudinal` rendered; `notes_only`, `longitudinal_no_pros`, and
`pros_only` derived from it) with its own mechanisms, contexts, burden- and
SES-driven cadence, daily bursts, informative PRO dropout, and event-driven
records: one note per note-bearing encounter, telephone, portal, nursing, and
social-work notes included (about 35 notes and 12,000 words per patient at the
median), composed like EHR notes from written narrative, sections copied forward
from earlier notes, and imported lab tables, vital signs, and medication lists.
A configurable note writer writes the narrative (an OpenAI-compatible server
such as vLLM with an open-weights model, or a Claude endpoint of a Databricks AI
Gateway). `finalize` and `verify` refuse an arm where QC dropped more than 10%
of a corpus's rendered patients. There is a visible validation arm and two sealed test arms
(`test_iid`, `test_shift`). Corpora have different context pools (2,000 to 20,000 patients,
geometric across each arm's corpora), and each draw scores cohorts of the grid sizes 100 to
10,000 below a corpus's pool plus the whole pool (`layout --arm ARM` lists them). Their rendered records are reused by the prior
rounds (below), which add program-mechanism draws to them (`add-draws`); the
designed draws of the test arms are scored only inside the rounds' sealed
reserve. The `ceiling`
command runs the same methods on each cohort's true patient characteristics,
either as the record documents them or with the mechanisms' derived features,
which separates what is lost turning records into features from the estimator's
own error.

```bash
python -m heldout_bench.cli generate --arm validation --generator all --writer openai --base-url http://HOST:8000/v1 --model SERVED_MODEL_ID
python -m heldout_bench.cli finalize --arm validation
python -m heldout_bench.cli layout --arm validation   # pools, query rows, and cohort sizes per corpus
python -m oci.evaluation.sealed run --tier validation --run-kind val_2026-12-09 --methods benchmarks/sealed_methods_2026-12-09.json
# The same methods on the documented true characteristics, compared with the run above
python -m oci.evaluation.sealed ceiling --tier validation --methods benchmarks/sealed_ceiling_documented_2026-12-09.json \
  --compare artifacts/heldout_eval/validation/val_2026-12-09/results.json
```

See [Evaluating the causal foundation models](docs/pfn_evaluation.md) and the
[held-out benchmark specification (`2026-12-09`)](docs/design_notes/heldout_benchmark_spec_2026-12-09.md).

## Develop the foundation-model priors in rounds

The foundation models are trained on a frozen *program library*: a hierarchical,
simplicity-weighted grammar over causal data-generating programs (the numpy-only
`causal_programs/` language) mixed with fixed small-feature programs and the
legacy tabular families, so the tabular model also covers tables with one or a
few columns (`small_p_fixes`). Each prior round freezes a library, trains both
models on it (`scripts/train_programs_round.sh`; later rounds warm-start), and
scores them on mechanisms that an isolated challenger wrote after the freeze
without seeing the library: a visible val split, and a sealed test split
unsealed once per round. The mechanisms are tabular programs, which simulate
their own patients as numeric tables, and record programs, which assign a
treatment and an outcome to rendered held-out patient records. The rounds read clinical notes as clause-aware 64-token
chunks encoded without truncation (`multimodal_presence_chunks64_rich_2026-12-11` for
the explicit-feature methods), so no part of a note's text is cut, and Stage 3 needs an `mmai_v23` cache built
with `NOTE_CHUNK_TOKENS=64`. Round 1's Stage 3 (`MultimodalTabularPFN_programs_round01`)
reads long records: every chunk of every note (up to 2,048 per patient, failing
closed below 95% retention for 90% of the patients), a 15-type note vocabulary,
learned pooling of each note's chunks, and Stream-C episodes from a cache of the
training-side rich-records corpus with treatment and outcome from the round's
library, beside Stream A (notes moved back by the rich corpus's last-note gaps),
Stream B, and tabular replay. Round 1 trains at contexts up to 20,000 patients
(Streams A and C and tabular replay; Stream B up to 5,000), with note streams kept in
host memory and full gradients through every context patient's encoding; its tabular model (`SparseTabularCausalPFN_programs_round01`) trains on
contexts of 80 to 20,000 rows, and tabular program cohorts run from 50 to 20,000 rows.
`scripts/profile_pfn_context_scaling.py` measures GPU memory and time per context
size on the training GPU before such a launch. A program counts as novel when its description length
under the frozen grammar is high or the grammar cannot express it; unusual
parameter values alone do not count. Only primary-cell programs are taken, and a
record program only when some record type of each arm it is drawn on documents all
its required columns together (categorical columns read only by level). Registration
takes only checkpoints trained on the frozen round library, and scoring and
pre-registration refuse a split whose generated cohorts do not account for every
assigned program. Each endpoint's
primary interval is program-level: it resamples record programs rather than
their draws, and the cluster-bootstrap interval, conditional on the split's
programs, is reported as secondary. The classical baselines use the rounds' own
settings files, tuned on visible data with a grid whose leaf sizes scale with
the rows and whose selection admits only settings that can split at every
scored context size (`benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json`);
pre-registration and sealed runs refuse settings that are not tuned on the current
round's validation data (each settings file carries a tuning provenance record, and
each round has its own raw-X settings file). What each library's training draws
contain is profiled (`library profile`). From round 2 the routine prior update is
deterministic code (`library optimize`): under a versioned, bounded update policy
driven by the unsealed test feedback, it searches the grammar's listed parameters,
locks finalists before confirmation, and adopts one only if it passes every
per-set check on every confirmation seed set and its gain over the replay control
is large enough (in feedback mode, with a pooled significance test on each selected
weakness); the freeze needs its verified decision or a
recorded override, and the prior designer handles its review list and new mechanism
families. A reserve written once by another isolated
author is scored every round and stays sealed until the user unseals it; per-round
test results are development checkpoints and the reserve is the confirmatory
measure. A pool authored under a faulty rule can be reset before anything is
scored, and a frozen library before anything of its round is submitted, trained, or
scored. The round's mechanisms are then folded into the material later libraries
may use (with any operator plugins they carry, which a library declares). The prior
designer, challenger, and reserve author run as separate clean-room Claude Code
sessions (`python -m oci.rounds barrier run`): the challenger and reserve author
in a room holding only copies of what they may read, with one path-checked
command, and the designer in a clone of the repository under Claude Code's OS
sandbox. `barrier selftest` checks these barriers from the sessions' recorded
tool calls before any role runs, and the `prior-rounds` skill
(`.claude/skills/prior-rounds/SKILL.md`) runs the procedure with explicit gates
for commits, GPU jobs, and LLM spend.

```bash
python -m causal_programs catalog                       # the program language
python -m oci.rounds status                             # what is frozen, closed, generated, sealed
python -m oci.rounds library check --round 1            # library hash, DL quantiles, small-P shares
python -m oci.rounds library profile --round 2 --against 1 --library draft=PATH   # designer: what training draws contain
python -m oci.rounds library optimize --round 2 --jobs 8 # deterministic library update from round 2 (--verify rechecks)
python -m oci.rounds barrier selftest                   # probe the barrier sessions (a few cents of Haiku)
python -m oci.rounds barrier run --role heldout-challenger --round 1   # the round's held-out programs
ROUND=01 STAGE=both ./scripts/train_programs_round.sh   # round-1 tabular + Stage-3 training (GPU host)
python -m oci.rounds evaluate --round 1                 # visible val scores
python scripts/tune_cate_baselines.py run --grid benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json \
    --suites raw_x --round 1 --out artifacts/prior_rounds/baseline_tuning/raw_x_round_01   # raw-X baseline settings
python -m oci.rounds unseal --round 1                   # the round's test report, after its sealed run
```

To run rounds, do the one-time setup in
[Prior rounds](docs/prior_rounds.md#setup-on-a-machine) (the sealed root in the git-ignored
`.claude/settings.local.json`; `claude` and `bwrap` on `PATH`; the held-out corpora
rendered once, with the `heldout_bench` freeze committed before the test arms), start
Claude Code from the repository root, and ask for a step with `/prior-rounds` (for example
`/prior-rounds Start round 1`). The round-1 order is in
[Running rounds with Claude Code](docs/prior_rounds.md#running-rounds-with-claude-code).

## Documentation

| Guide | Scope |
|---|---|
| [Glossary](docs/glossary.md) | Terms used throughout the documentation |
| [How OCI works](docs/how_it_works.md) | End-to-end walkthrough of both stages |
| [Stage 1 architectures](docs/stage1_architectures.md) | The ten evidence architectures, selection rules, Stage 1 evaluation, and attribution and ablation of Stage 2 results |
| [Stage 2 selection](docs/stage2_selection.md) | Evidence, ranking, model choice, nuisances, DINA, diagnostics, and limitations |
| [Configuration](docs/configuration.md) | Configuration keys, command-line flags, launcher, outputs, resume, and reselection |
| [Explicit-only extraction](docs/configuration.md#explicit-only-workflow) | Supply variables and ontologies, extract them with an LLM, and run Stage 2 without discovery |
| [Tabular analysis](docs/configuration.md#tabular-workflow) | Supply measured columns and run the ensemble and diagnostics without an LLM |
| [Standalone HTR](docs/standalone_htr.md) | Treatment effects from HTR models alone, per outer fold: Stage 1's cross-fitted HTR ensembles, or one joint network |
| [Serving](docs/serving.md) | LLM endpoints, managed vLLM pools, and hardware presets |
| [Note-writer servers](docs/note_writer_servers.md) | The servers that write synthetic notes (held-out: Inkling 2 Mini; training: Nemotron 3.5 Super), each model's chat-template and reasoning behavior, `--skip-reasoning`, per-note-type length calibration, and measured settings and costs |
| [Optional extensions](docs/optional_extensions.md) | Optional Stage 2 steps and the standalone `oci run` workflows |
| [Synthetic data](docs/synthetic_data.md) | The synthetic cohort generator, causal roles, generation-time factors, re-equation, bundled cohorts, and oracle columns |
| [Longitudinal causal model](docs/longitudinal_model.md) | End-to-end and 3-stage `MultimodalTabularPFN` training across LLM-designed oncology studies using notes (with unsupervised numeric anchoring and HTR `ChunkNumberSummary`), labs, encounters, vitals, PRO-CTCAE histories, and informative-presence/burstiness modeling; named Stage-3 training presets (`MultimodalTabularPFN_2026-12-09`, `MultimodalTabularPFN_programs_round01`, archived `MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10`), the long-record feature preset with learned within-note chunk pooling, Stream-C rich-records episodes (`oci.longitudinal.rich_cache`), the Stream-A note-day shift, and program-library Stream-B mechanisms and warm starts |
| [Longitudinal PFN experiments](docs/longitudinal_experiments.md) | Training runs, diagnostic probes, `TinyOncBERT` distillation, `ExplicitMultimodalFeaturizer` / `MultimodalTabularPFN` pre-training history, `S0/n5000` raw-note ablations, Full-LLM benchmarks, and cross-fit adaptation results |
| [Multimodal PFN design note](docs/design_notes/frozen_head_multimodal_pfn.md) | Architectural design note on the 3-stage pipeline, ATE-vs-CATE error decomposition, freeze-vs-train rationale, frozen-ARD cold-start warmup, and negative raw-note ablations |
| [Training datasets & evaluation benchmarks](docs/datasets_and_benchmarks.md) | Reference tables detailing construction of Stage 1 (`TinyOncBERT`), Stage 2 (8-family tabular prior with `informative_presence_ehr`), Stage 3 (multimodal `mmai/v23` + `nemotron_5000` across exhaustive modality subsets), evaluation suites, and leakage/isolation guarantees |
| [Sparse tabular CausalPFN](docs/tabular_pfn.md) | Zero-shot tabular causal foundation model (`oci.tabular_pfn`) for candidate tables from one column up to `P = 3,500+` features, with calibrated confounder/modifier/instrument role reports, the program-library prior (`--prior-library`), small-P settings (`small_p_fixes`), warm starts (`--init-from`), numerical settings, and training presets (`SparseTabularCausalPFN_2026-12-09`, `SparseTabularCausalPFN_programs_round01`) |
| [Sparse tabular PFN experiments](docs/tabular_pfn_experiments.md) | Architectural design log, bug fixes, 7-/8-family prior iterations, calibration ablations, and synthetic + real Stage-2 benchmarks |
| [Evaluating the causal foundation models](docs/pfn_evaluation.md) | Tiers, metrics, classical baselines, the held-out cohort generator (`heldout_bench`), and the sealed evaluator |
| [Prior rounds](docs/prior_rounds.md) | Iterative program-library priors with rolling held-out mechanisms: the program language (`causal_programs`), a round's steps (`python -m oci.rounds`), the deterministic library update (`library optimize`), novelty, endpoints, the reserve, the clean-room barrier sessions, setup, and limits |
| [Challenger guide](docs/prior_rounds_challenger.md) | What the held-out challenger and reserve author read: round rules, tags, commands, and the documented record columns (`python -m heldout_bench.cli schema`) |
| [Prior rounds protocol](docs/design_notes/prior_rounds_protocol.md) | Roles, files, submission and novelty, split assignment, generation, methods, endpoints (`E1`/`E2`/`G1`/`G2`), pre-registration, unseal, fold, and ledger events |
| [Record realism targets (2026-12-11)](docs/design_notes/record_realism_targets_2026-12-11.md) | The shared contract for the held-out and training records: note types (telephone, portal, nursing, and social work included), per-type rates and lengths, narrative, copied-forward, and imported sections, writer rules, QC invariants, new documented cadence columns, and pilot acceptance |
| [Held-out benchmark specification (2026-12-09)](docs/design_notes/heldout_benchmark_spec_2026-12-09.md) | Contexts, world model, SES/access latent and burden- and SES-driven cadence, daily bursts, informative PRO dropout, nonlinear/interacting mechanisms, partial-modality generators (`longitudinal_no_pros`, `pros_only`), QC, splits, export, and seeds of `heldout_2026-12-09` |
| [Sealed evaluation pre-registration (2026-12-09)](docs/design_notes/pfn_sealed_preregistration_2026-12-09.md) | Single-run `sealed_2026-12-09` protocol, `SparseTabularCausalPFN_2026-12-09` & `MultimodalTabularPFN_2026-12-09` recipes, primary endpoints (`P1`/`P2`/`P4`), mechanism-family & SES equity strata, and deviation log |
| [Benchmarks](docs/benchmarks.md) | The scenario registry, seeds and the confirmatory rule, the benchmark commands, metrics, and caveats |
| [Sample-size calculator](docs/sample_size_calculator.md) | Simulation-based sample sizes for discovering effect modifiers with a binary outcome, with Stage 2's orthogonal tests or a lasso: the dashboard, inputs, mechanism, selectors, and outputs |
| [R-learner weighting](docs/design_notes/r_learner_weighting.md) | Design note on weighted and unweighted effect objectives |

## Citation

```bibtex
@software{oci2024,
  author = {Kehl, Ken},
  title = {Oncology Causal Inference: Treatment Effect Estimation from Clinical Text},
  year = {2024},
  url = {https://github.com/kenlkehl/onc-causal-inference}
}
```

## License

OCI is distributed under the [MIT License](LICENSE).
