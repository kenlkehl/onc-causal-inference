# Oncology Causal Inference (OCI)

**For patients with this clinical history, how much would the chance of
response change if they received treatment B instead of A?**

OCI studies this question with a **prior-data fitted network (PFN)**, a
foundation model that learns from simulated oncology studies. It uses the
treatments and outcomes of a reference cohort to interpret a new patient’s
pretreatment record. It estimates the expected outcome under each treatment
and the difference between them.

[Watch the captioned walkthrough (2 min 37 s)](docs/media/foundation-model.mp4?raw=true)
· [Read the transcript](docs/media/foundation-model-transcript.md)
· [Install](#installation)
· [Run a prediction](#predict-for-a-new-cohort)
· [Train the models](#train-the-foundation-models)
· [Evaluate results](#evaluate-the-causal-foundation-models)

## How the causal foundation model works

Imagine a patient who received A and responded by six months. Would they
have responded under B? The chart records only what happened under A. In a
simulation we can specify the **probability of response under both
treatments** for the same patient profile. That gives us a way to teach
the model and check its estimates.

![Training compares predicted responses under A and B with the simulator's probabilities. In a new cohort the model estimates 40% under A and 52% under B, a difference of 12 percentage points. All numbers are illustrative.](docs/media/foundation-model.svg)

### What happens in one training study?

1. **Simulate a study.** The simulator draws equations for how patient characteristics
   influence treatment choice and outcomes. Disease severity might influence
   both, making it a *confounder*. A biomarker might change the benefit of B
   relative to A, making it an *effect modifier*.
2. **Show the model a cohort.** For the *context* patients, it sees baseline
   characteristics, treatment received and the observed outcome. For each
   *query* patient, it sees only baseline characteristics.
3. **Predict both outcomes.** The model fits regressions within the cohort
   to predict treatment choice and outcome. It looks for patterns in the
   errors. Did patients who unexpectedly received B respond more often than
   predicted? Did that pattern vary with the biomarker? A neural network
   weighs evidence across patients and features to refine both estimates.
4. **Compare with the simulated truth.** In the diagram the model predicts
   a 5 percentage point advantage for B. The simulator specifies 10 points.
   Errors in the two arm predictions and their difference help update the
   network. The next study can have a different population, treatment rule
   and outcome.

The distribution of studies is the model’s *prior*. Across many studies,
the [PFN](https://arxiv.org/abs/2112.10510) learns which patterns to look
for. When it encounters a new cohort, it fits the within-cohort regressions
again while keeping the network weights fixed. This is **in-context learning**.

### What does a prediction mean?

In the fictional example above, **52% under B minus 40% under A gives +12
percentage points**. This is an estimated *conditional average treatment
effect* (CATE) for patients with this baseline profile. An individual
patient’s outcome remains uncertain.

Each multi-outcome PFN learns three kinds of comparisons. Choose one
outcome for a given cohort. Treatment A is coded 0 and B is coded 1.

| Study question | Prediction under A and under B | Effect reported as B minus A |
|---|---|---|
| Will the patient respond by six months? | Probability of response | Risk difference. A value of 0.12 means 12 percentage points. |
| What will the symptom score be at six months? | Mean score | Mean difference in the score’s original units. Lower scores may be better. |
| How many days will the patient live during the first year? | Restricted mean survival time (RMST) through day 365 | Days gained or lost. A change from 270 to 290 days means 20 more days alive during the first year. |

For survival, choose the horizon in advance. The model predicts both
restricted means directly. If a patient is still alive when observation
ends before the horizon, the model estimates the remaining time as an
input feature. This step uses a Cox approximation and can introduce bias
when prognostic effects change over time or differ by arm.
The [RMST guide](docs/rmst_training_and_validation.md) explains how to
choose a horizon and check follow-up under each treatment.

A causal interpretation depends on the study design. Define eligibility,
the treatment decision and the start of follow-up consistently. Check
whether similar patients received both treatments, whether the records
capture common causes of treatment and outcome, and who was lost to
follow-up. Accuracy in real patient populations remains an open research
question.

## Which PFN fits the data?

| Available before treatment | Model | How it uses the record |
|---|---|---|
| A table with one row per patient | [SparseTabularCausalPFN](docs/tabular_pfn.md) | Learns from numeric and categorical columns, including patterns of missing data. |
| Clinical notes, dated measurements or both, optionally with baseline columns | [MultimodalTabularPFN](docs/longitudinal_model.md#predict-with-a-stage-3-multimodal-pfn) | Combines the tabular PFN with a model of the patient’s history. |

The multimodal PFN uses a local language model, **TinyOncBERT**, to encode
passages from notes. A second network follows changes across notes, labs,
visits, vital signs and patient-reported symptoms. Two patients might have
the same latest lab value but very different trends. The network contributes
32 learned features per patient alongside explicit features from the record
and any baseline columns you supply.

## Installation

Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). The following
commands check out the PFN branch and show both prediction interfaces.

```bash
git clone --branch feature/pfn-sealed-evaluation https://github.com/kenlkehl/onc-causal-inference.git
cd onc-causal-inference
uv sync --frozen
source .venv/bin/activate
python -m oci.tabular_pfn.cli predict --help
python -m oci.longitudinal.multimodal_pfn predict --help
```

The repository includes model code, training recipes and simulators.
**Prediction requires trained weights.** Point `--run-dir` at a directory
containing a compatible `checkpoint.pt`. For multimodal prediction, also
supply the local TinyOncBERT files at the path recorded in the checkpoint
or with `--backbone-path`. Both prediction commands run locally on CPU
or CUDA. The [training examples](#train-the-foundation-models) use the same
run directories as the prediction examples.

## Predict for a new cohort

Prepare two files with one row per patient. Use unique `patient_id` values
and keep the two groups disjoint.

- **Context** includes baseline records, `treatment_indicator` (0 or 1) and
  the observed outcome. Include both treatment groups.
- **Queries** include the same baseline fields for new patients. Leave
  treatment and outcome out. Use measurements available before the treatment
  decision. Check notes for copied-forward plans or orders that reveal the
  selected regimen.

The examples use a binary outcome called `outcome_indicator` (0 or 1).
Replace the input paths with your files and use a fresh output path each time.

### Predict with a trained tabular PFN

Use CSV or Parquet. The command considers the remaining eligible columns
as candidate features, so remove unrelated identifiers, future events and
other outcomes before running it.

```bash
python -m oci.tabular_pfn.cli predict \
  --run-dir artifacts/SparseTabularCausalPFN \
  --context context.parquet --queries queries.parquet \
  --outcome-type binary --output risks.parquet
```

For a single labeled cohort, omit `--queries` and add `--cv-folds 5`.
Each patient is then scored using the other four folds as context.

### Predict with a trained multimodal PFN

Use Parquet with matching event-list columns in both files. Supply at
least one of `notes`, `labs`, `encounters`, `vitals` and `pros`. The
[record format](docs/longitudinal_model.md#predict) describes the timing
of events relative to the treatment decision. This example also supplies
baseline `age` and `stage` columns.

```bash
python -m oci.longitudinal.multimodal_pfn predict \
  --run-dir artifacts/MultimodalTabularPFN \
  --context chart_context.parquet --queries chart_queries.parquet \
  --tabular-cols age,stage --outcome-type binary \
  --output chart_risks.parquet --device cuda --low-memory
```

Omit `--tabular-cols` to use the histories alone. The
[low-memory option](docs/longitudinal_model.md#gpu-memory-and-numerical-agreement)
keeps large intermediate representations in system RAM. Every query still
uses the full context cohort. For reproducible comparisons, keep the
device and batch settings fixed. Small numerical differences can change
how the model groups note passages and measurements mentioned in text.
Check how closely the resulting estimates agree on a representative
sample before switching hardware.

With either model you can suggest roles for baseline columns, for example
`--confounder-cols age,stage --modifier-cols biomarker`. Include those
columns in both files. The model treats the suggestions as hints. Study
design and subject expertise determine whether adjustment is adequate.

### Read the predictions

The output Parquet file contains one row per query patient. In the response
example, `risk_control` is 0.40, `risk_treated` is 0.52 and `risk_difference`
is 0.12. To change the endpoint, replace the binary option in either command
and supply the corresponding labels in the context file.

| Options | Context outcome columns | Estimates under A and B | Difference |
|---|---|---|---|
| `--outcome-type binary` | `outcome_indicator` | `risk_control`, `risk_treated` | `risk_difference` |
| `--outcome-type continuous --outcome-col score` | `score` | `outcome_control`, `outcome_treated` | `treatment_effect` |
| `--outcome-type rmst --horizon-days 365` | `event_time` in days, `event_indicator` (1 for an event, 0 for censoring) | `rmst_control_days`, `rmst_treated_days` | `rmst_difference_days` |

Check `propensity_score`, the estimated probability of receiving B.
`outside_overlap` flags estimates below 0.05 or above 0.95. Review how
well the context represents each patient profile, especially for long
follow-up or uncommon treatment choices.

For [patient-level intervals](docs/patient_intervals.md), add
`--ci-resamples 1000`. Resampling context patients estimates how much
each arm prediction and the difference vary with the cohort. The network
weights stay fixed. In simulations, model bias sometimes caused even
narrow intervals to miss the true effect. The arm standard deviations in
the default output describe the model’s predicted spread.

## Train the foundation models

The training presets target a mix of **50% binary, 25% continuous and
25% RMST** studies. Each study has one endpoint. The same network learns
from all three. The examples launch full GPU training runs. Use fresh run
directories for new models.

### Start with the tabular model

The [unified study generator](docs/unified_prior.md) draws equations for
assignment, prognosis and treatment effects and measures the variation they
produce. It works on simulated tables and cached records. Its
[starting distribution](benchmarks/prior_rounds/library/unified_v5.json)
sets the chances of each design choice. For example, in 25% of tables with
at least 20 columns, it deliberately restricts all three equations to a
shared pool of one or two columns. The model has to find them among many
irrelevant or correlated measurements. In other studies the generator
reserves predictors that affect treatment benefit only in combination.
It also generates fully measured confounding under both effective and
ineffective treatments. The [coverage checks](docs/unified_prior.md#checking-realized-coverage)
count which combinations actually occur. The generator independently
includes studies with rare or common treatment use and studies with
[low or high untreated event risks](docs/unified_prior.md#treatment-rates-and-untreated-event-risks).
The fixed generator is experimental. [Promotion](docs/unified_prior.md#compare-candidates)
requires a matched full-scale comparison with the reference on all three
outcomes, including studies with 2,000 columns.

```bash
python -m oci.tabular_pfn.cli train \
  --preset SparseTabularCausalPFN --run-dir artifacts/SparseTabularCausalPFN \
  --device cuda
```

This command keeps the study distribution fixed throughout training.
The optional teacher is reserved for experiments.

Each of 45,000 updates uses 12 studies. Each study has 80 to 20,000 context
patients and 128 query patients. Alongside the two arm outcomes and their
contrast, the model learns to estimate treatment assignment and recognize
variable roles. Training sometimes supplies partial, noisy role hints.
Follow progress in `metrics.jsonl` and see the
[multi-GPU guide](docs/prior_rounds.md#multi-gpu-pfn-training) for distributing
studies across GPUs and resuming from checkpoints.

The [precision guide](docs/tabular_precision.md) explains the ridge solver,
FP32 study attention, hardware benchmarks and how to continue a checkpoint
under different arithmetic.

### Add patient histories

The multimodal preset starts from the tabular checkpoint. It trains the history
encoder with the tabular weights frozen for 250 updates, then lets both
components adapt together. Its 1,500 updates draw on four sources.

| Source | What it teaches the model |
|---|---|
| Cached patient histories (Stream A) | Use variation in recorded events and the timing of visits in the `mmai/v23` corpus. |
| Simulated histories (Stream B) | Work with different combinations of available data and informative patterns of missing observations. |
| Detailed synthetic charts (Stream C) | Combine long notes, repeated measurements and optional structured variables, including when a site can supply only part of a chart. |
| Tabular replay | Retain the ability to learn from a cohort of baseline measurements alone. |

The [Stream C recipe](docs/design_notes/stream_c_documentation.md) covers
17 cancers. It specifies 71 training cohorts and nine monitoring cohorts
of 500 to 25,000 patients each. It varies the available history and uses
multiple note writers. A chart can be reused across studies with different
treatment and outcome mechanisms.

Prepare [TinyOncBERT and the history caches](docs/longitudinal_model.md)
before launching the multimodal run. The [multimodal preset](oci/longitudinal/multimodal_pfn_presets.py)
expects the tabular run above, `artifacts/tinyoncbert_6l_384d`,
`artifacts/mmai_v23_multimodal_cache_chunks64` and
`artifacts/rich_records_cache_mixed_rmst`.

```bash
python -m oci.longitudinal.multimodal_pfn train \
  --preset MultimodalTabularPFN --run-dir artifacts/MultimodalTabularPFN \
  --device cuda
```

## Evaluate the causal foundation models

To check the tabular checkpoint, generate eight small studies from its
starting distribution. This example uses fresh development seeds.

```bash
python -m oci.tabular_pfn.cli evaluate \
  --run-dir artifacts/SparseTabularCausalPFN \
  --seed 42 --studies 8 --context-size 128 --query-size 32 --num-features 32
```

In the JSON output, compare `norm_cate_rmse` with `norm_zero_cate_rmse`,
the error from predicting no benefit for anyone. Lower is better. Inspect
`by_outcome_type` to see where performance differs. Eight studies can
verify the workflow. For evidence of generalization, use
[independently designed studies](docs/pfn_evaluation.md) and ask three
questions.

- **Accuracy.** How far are the arm predictions and treatment differences
  from the simulated truth? Compare with predicting zero benefit, using
  observed arm means and fitting conventional estimators.
- **Ranking and calibration.** Can the model identify the patients likely
  to benefit most? When it predicts a 10 percentage point advantage, is
  the average benefit for those profiles close to 10 points? A model can
  rank patients correctly while consistently understating the differences.
- **Transfer.** How do estimates change with new treatment mechanisms,
  shorter histories, different note types or selective loss of follow-up?
  The [held-out benchmark](docs/design_notes/heldout_benchmark_spec_2026-12-09.md)
  varies how care is documented independently of the training generator.

With real records, we observe only the outcome under the treatment each
patient received. Agreement with those outcomes alone cannot establish
the accuracy of patient-level treatment contrasts.

### Adapt the training distribution

The experimental [outer loop](docs/unified_prior.md#online-teaching)
asks which studies help the model improve on its current weaknesses.
For example, a model might invent large differences in benefit when only
one of hundreds of measurements matters. The loop measures performance on the same panel of synthetic
examples at the start and end of each 32-step window.
Each case has a paired copy with irrelevant columns added to the same patients.
The teacher scores untreated outcomes, treatment assignment, average benefit,
real differences in benefit and spurious differences separately. It gives
harder cases more weight within each score. Every 1,024 updates it can
adjust the sampling probabilities. Each study retains a 20% chance of coming from
the unchanged starting distribution.

These feedback studies are part of training. Independently authored
validation studies and sealed tests stay outside the loop. Compare the
adaptive and fixed runs at equal training budgets and check all three endpoints.
In the [short CPU comparison](docs/unified_prior.md#fixed-versus-adaptive-cpu-pilot)
the two approaches had similar errors. Extra columns still caused the model
to predict differences in benefit that the simulator had never assigned.

## Further reading

| Question | Guide |
|---|---|
| What do the model and training settings control? | [Tabular architecture](docs/tabular_pfn.md) · [Tabular preset](oci/tabular_pfn/presets.py) · [Multimodal architecture](docs/longitudinal_model.md) |
| How are synthetic notes produced and encoded? | [Record generation](docs/synthetic_data.md#rich-multi-note-training-records) · [Note writers](docs/note_writer_servers.md) · [Stream C cache](docs/design_notes/stream_c_documentation.md#building-the-stream-c-cache) |
| How are predictions tested? | [Evaluation protocol](docs/pfn_evaluation.md) · [Continuous outcomes](docs/continuous_training_and_validation.md) · [RMST](docs/rmst_training_and_validation.md) |
| How reliable are the estimates? | [Patient intervals and coverage](docs/patient_intervals.md) |
| How are new studies kept separate from training? | [Challenger guide](docs/prior_rounds_challenger.md) · [Rounds protocol](docs/design_notes/prior_rounds_protocol.md) |

The repository also includes a separate [text discovery workflow](docs/text_discovery.md)
for researchers who want to identify and extract named clinical variables.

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
