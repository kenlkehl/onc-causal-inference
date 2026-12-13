# Synthetic data

OCI includes a generator for synthetic oncology cohorts with a known causal
structure, and two bundled 1,000-patient cohorts made with it. Because the true
treatment effect of every synthetic patient is known, these cohorts let you
check whether the workflow recovers the confounders and effect modifiers that
generated the data, and how close its estimated effects are to the truth. Terms
such as [confounder](glossary.md#confounder),
[effect modifier](glossary.md#effect-modifier), and
[oracle columns](glossary.md#oracle-columns) are defined in the
[glossary](glossary.md).

The generated notes depend only on patient characteristics and never mention
the treatment or the outcome, so one corpus can serve many treatment and
outcome equations. [Re-equation](#re-equation) recomputes treatment and outcome
over an existing cohort in Python, without an LLM. Factors that change the text
itself ([generation-time factors](#generation-time-factors)) are chosen when a
corpus is generated.

## Longitudinal multimodal cohorts

The `longitudinal` subcommand simulates an oncology cohort with a binary
six-month progression outcome under two hypothetical regimens. It generates
the pretreatment histories first, then uses measurements from those histories
to assign treatment and compute both potential-outcome probabilities. The
default note renderer runs offline.

```bash
python -m synthetic_data.cli longitudinal --dataset-size 5000 --seed 42 \
  --dgp-seed 101 --output-dir ./synthetic_output_longitudinal
```

`dataset.parquet` has one row per patient. Each modality is a Parquet list of
records in chronological order. Every event carries an integer
`day_from_index`, with negative days before the treatment decision at day zero.
`delta_years` measures time since the previous event **in the same modality**,
using 365.25 days per year. The first event has a null interval. Panels
collected on the same day have a zero interval between them. The shared day
coordinate lets a reader align a note, blood draw, and vital signs from one visit.

| Column | Contents |
| --- | --- |
| `notes` | Timestamped narrative notes with activity, symptoms or visit findings, and ECOG performance status. `clinical_text` also provides the joined notes for existing text workflows. |
| `labs` | One panel per event. `CBC_DIFF` includes red cell indices, platelets, WBC, and a five-part differential with absolute counts and percentages. `BMP` has eight chemistry components. `CMP` adds albumin, total protein, bilirubin, ALP, AST, and ALT. Each result has a component name, numeric value, and unit. |
| `encounters` | One encounter per visit with a setting (`outpatient`, `emergency`, `inpatient`, `infusion`, `telehealth`), an ICD-10-CM diagnosis code list (primary cancer plus physiology- and comorbidity-linked codes), and a CPT code list (E/M, labs, infusion, and imaging procedures). |
| `vitals` | Weight in kg, systolic and diastolic pressure in mmHg, pulse, respiratory rate, temperature in Celsius, and oxygen saturation in percent. |
| `pros` | One submitted adult PRO-CTCAE questionnaire per event. Each carries `instrument`, `recall_days`, and a list of `{symptom, attribute, score}` responses. A score is an ordinal integer from 0 to 4, or null for an unanswered item. |

The chemistry component lists follow the National Library of Medicine’s
[BMP](https://medlineplus.gov/lab-tests/basic-metabolic-panel-bmp/) and
[CMP](https://medlineplus.gov/lab-tests/comprehensive-metabolic-panel-cmp/) descriptions.

Patients have 4–12 irregularly spaced visits. A patient-specific course of
illness influences visit frequency, ordering intensity, function, kidney measures,
blood counts, weight, vitals, comorbidities, and emergency or inpatient attendance.
The first and last visits include notes, labs, encounters and vitals. Intermediate
visits have severity-dependent combinations of notes, panels, and vitals. The
distributions are stylized simulation assumptions.

The simulated questionnaire selects 11 items from the NCI adult English
PRO-CTCAE v1.0 item library. Fatigue, shortness of breath, and decreased
appetite each use severity and interference. Nausea uses frequency and severity.
General pain uses frequency, severity, and interference. Each response describes
the preceding seven days. The adult instrument specifies the response options
for each attribute. When electronic branching skips a follow-up after a zero,
the generator records zero. An unanswered question and its dependent follow-ups
have null scores. [NCI item library](https://healthcaredelivery.cancer.gov/pro-ctcae/instruments/pro-ctcae/pro-ctcae_english.pdf)
and [NCI scoring guidance](https://healthcaredelivery.cancer.gov/pro-ctcae/faqs.html).

Surveys are scheduled weekly for up to 12 weeks ending at the last pretreatment
visit, including between visits. Earlier weeks have a 20% chance of a missed
form. Illness during the recall week, patient-specific symptom levels, and
correlated weekly fluctuations drive the responses. The final form always
includes both fatigue scores so that every simulated patient has an observed
fatigue history. These collection and response distributions are simulator choices.

The equation inputs are the latest documented ECOG score, latest log
neutrophil-to-lymphocyte ratio, annualized creatinine change, annualized
percent weight loss, emergency visit count in the preceding 180 days, and the
mean of the patient's recorded fatigue-interference responses. This last
quantity is a simulation covariate. The default DGP uses it as both a
confounder and an effect modifier.
`metadata.json` records their roles, standardization constants, equation
coefficients, and event counts per modality. `treatment_indicator` and `outcome_indicator`
are the observed assignment and outcome. For evaluation or supervised
simulation tasks, `true_y0` and `true_y1` are the exact arm-specific risks
and `true_ite` is their difference. Read the five modality columns explicitly
when constructing patient inputs to keep the `true_*` fields out of them.

Keep `--seed` fixed and change `--dgp-seed` to expose identical offline
histories to different treatment policies and response functions. Change only
`--seed` to sample different patients under the same equations. The existing
`reequation` command can also vary roles and equations on the saved dataset,
carrying the nested observations and the exact note wording forward.
The default schema version is 2. Use `--schema-version 1` with the original
seeds and prior to replay a four-modality cohort and its original equations.

Use `--prior mixed` to draw new role assignments, intercepts, treatment
effects and outcome equation shapes for each DGP seed. This is the original six-variable training prior. New model runs use the study-design bank described below.

To use the repository’s OpenAI-compatible note writer, supply an endpoint
and model. By default, the writer receives the pretreatment facts from a single visit and
the simulator appends the recorded ECOG score. Pass `--realistic-notes` (and optional
`--omit-absent-prob`) to generate multi-section clinic notes where the LLM weaves ECOG and
clinical findings naturally into varied physician prose without a verbatim ECOG suffix.
Pass `--paraphrase-bank PATH` for fast offline multi-section notes drawn from a reusable
LLM-authored paraphrase and EHR-scaffold sidecar (keeping causal ground truth bit-identical
for the same seeds).

```bash
# Build a reusable paraphrase + multi-section EHR scaffold sidecar for nemotron_5000
python -m synthetic_data.cli paraphrase-bank \
  --bank synthetic_data/designs/nemotron_5000.json.gz \
  --output synthetic_data/designs/nemotron_5000_paraphrases.json.gz \
  --api-url http://sn4622130540:8000/v1 \
  --model nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 --workers 16

# Generate a realistic full-LLM cohort for a single held-out design
python -m synthetic_data.cli longitudinal --dataset-size 1000 --note-style llm \
  --realistic-notes --omit-absent-prob 0.25 \
  --design-bank synthetic_data/designs/nemotron_5000.json.gz --design-id cervix_q04_v004 \
  --api-url http://sn4622130540:8000/v1 \
  --model nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 --num-workers 24 \
  --output-dir ./synthetic_output_longitudinal_llm
```

For a stratified 16-design held-out realistic full-LLM evaluation suite, run
`python scripts/generate_llm_eval_cohorts.py` (resumable; skips completed cohorts).

Use a fresh or empty output directory. A complete cohort is published together
with its configuration and metadata. LLM runs keep completed requests in a
sibling directory named `<output-dir>.note-cache` so an interrupted run can
reuse them when the same command is repeated. For reasoning models,
`--max-tokens` controls the total completion budget per note, including
reasoning tokens.

## Rich multi-note training records

The [Stream C production recipe](design_notes/stream_c_documentation.md) selects
80 cohorts totaling 220,000 planned patients with a 50/50 patient-level mixture
of NVIDIA Nemotron and Gemma NVFP4 writers. It varies history and documentation
style, then applies practice and patient capture policies during training.
The commands below describe the single-writer reference and general controls.

`python -m synthetic_data.cli rich-records` generates long, multi-note patient
records for training the causal foundation models. It implements the record
realism contract (`docs/design_notes/record_realism_targets_2026-12-11.md`,
`record_realism_v1`) and writes the versioned layout `rich_records_v1`. The
code is in `synthetic_data/rich_records/`. It imports only the standard
library, numpy, pandas, pyarrow, and other `synthetic_data` modules, never `oci`
or `heldout_bench`.

```bash
# Profile simulated records against the contract targets (no writer requests)
python -m synthetic_data.cli rich-records plan --limit 5 --patients-per-cohort 400

# Offline end-to-end run with the echo writer (tests and dry runs)
python -m synthetic_data.cli rich-records generate --output ./rich_fake --limit 2 \
    --patients-per-cohort 20 --fake-writer

# Pilot with a served writer model: 200 kept patients per context on three servers
python -m synthetic_data.cli rich-records generate --output ./rich_pilot \
    --cohorts lung_q01,testis_q01,myeloma_q01 --patients-per-cohort 240 \
    --base-url http://host1:8000/v1 --base-url http://host2:8000/v1 --base-url http://host3:8000/v1 \
    --workers 48 --temperature 0.7 --top-p 0.95

# Summarize a finished corpus
python -m synthetic_data.cli rich-records report ./rich_pilot
```

### Commands

- `plan` simulates and composes patients without rendering any note. It prints
  each note type's planned words (median, p10, p90), its LLM share, and its
  notes per patient against the contract targets, then the notes and words per
  patient and the telephone rates before and after the diagnosis. `--json`
  prints the full profile.
- `generate` renders a corpus. Options: `--output`, `--cohorts` (comma-separated
  training question IDs; default: all 80), `--limit`, `--patients-per-cohort`
  (default 500, every cohort), or instead `--cohort-size-range SMALLEST LARGEST`
  (cohort sizes geometrically spaced from SMALLEST to LARGEST over the run's
  cohorts, rounded to tens, and given to the cohorts in an order set by the seed,
  so size is unrelated to cancer or question) or `--cohort-sizes JSON` (a file
  mapping every cohort ID of the run to its patients); a cohort of N patients
  holds patient indices 0..N-1, so a larger cohort of the same question extends a
  smaller one with the same patients, and varying sizes are part of the run
  identity and the manifest's `settings`; `--seed` (default 20261211), `--shard-size` (default 50),
  `--workers` (patients rendered at once, default 8), `--imported-lab-share`
  (default 0.75), `--features-per-cohort` (default 8), `--narrative-length-scale`
  (default 1.0: each narrative section's requested words times this factor, rounded
  to ten words, a writer calibration from a pilot; the contract's targets and the
  measurements are unchanged, and the factor is part of the run identity and the
  manifest's `settings`), `--narrative-length-scale-type TYPE=SCALE` (repeatable:
  the factor for one contract note type, such as `diagnostic_report=2.5`, in place
  of `--narrative-length-scale`; also in the run identity and `settings`), `--max-repairs`
  (default 3), `--max-restarts` (default 2), `--cache-dir` (default
  `OUTPUT/cache`), and `--bank`. Writer options: `--base-url` (repeat it for
  several servers), `--model`, `--api-key-env` (default `OPENAI_API_KEY`),
  `--temperature` (default 0.7), `--top-p` (default 0.95), `--max-tokens`
  (default 2048), `--request-extra` (a JSON object merged last into every
  request body), `--enable-thinking`, `--timeout`, and `--fake-writer`. With Nemotron as the
  primary writer, add `--gemma-base-url` (repeatable), `--gemma-model`,
  `--gemma-share` and optionally `--gemma-api-key-env` for a mixture. The
  `--vary-documentation` switch on plan and generate enables variable source
  histories and imported lab shares. Generate also varies clinician prose.
  [Note-writer servers](note_writer_servers.md) lists the servers in use and the
  measured production settings and costs.
- `report PATH` summarizes `manifest.json`: counts, the rendered profile
  against the targets, the composition shares, the QC pass rates, and the kept
  fraction by planned note count. `--json` prints the measurement block.

A rerun of `generate` with the same arguments resumes. Finished shards are
verified by their file hashes and skipped, and unfinished shards are
recomputed, with completed writer responses served from the request cache. The
run identity in `run.json` must match. It covers the seed, cohorts, sizes, lab
share, repair limits, the package's code SHA-256, the design bank's SHA-256,
the prompt version, and the writer identity and settings. If any of them
differs, the command stops; start a new `--output` instead. The output is
deterministic: the same arguments and writer responses give the same bytes,
whatever `--workers` is.

### Output layout

```text
OUT/run.json                                       run identity
OUT/manifest.json                                  versions, writer, cohorts, counts, measurement, file hashes
OUT/cohorts/{question_id}/cohort.json              cancer, ICD-10-CM code, disease features and their sentences
OUT/cohorts/{question_id}/records/part-NNNNN.parquet      kept patients, canonical row schema
OUT/cohorts/{question_id}/documented/part-NNNNN.parquet   patient_id, the 70 documented columns, disease features
OUT/cohorts/{question_id}/notes_index/part-NNNNN.parquet  every planned note: day, type, subtype, words, QC result
OUT/cohorts/{question_id}/qc/part-NNNNN.jsonl             every attempt of every note: failed checks and problems
OUT/cohorts/{question_id}/done/part-NNNNN.json            shard marker with file hashes and QC counts
OUT/oracle/{question_id}/cohort_oracle.json        disease-feature loadings on the latent burden
OUT/oracle/{question_id}/part-NNNNN.parquet        latent truth per patient (true_* columns)
OUT/cache/shards/{question_id}/part-NNNNN.jsonl    writer responses of one shard, appended as they arrive
```

Records use the canonical row schema `patient_id, clinical_text, notes, labs,
encounters, vitals, pros`, read by `oci.longitudinal.events`. Each modality event
has an integer `day_from_index` of at most -1 and `delta_years`, which is the
gap to the modality's previous event in years (None for the first event). Each
modality is sorted by day. `clinical_text` joins the notes with `<new_note>`
separators.

Lab panels are `CBC_DIFF`, `BMP`, and `CMP` with the featurizer's canonical
components and units. A `CMP` replaces the `BMP` on the same day. LDH is its
own panel, `LDH`, with the component `ldh` in U/L; the featurizer hashes it as
an open-vocabulary lab.

The documented table holds the values the record documents, computed from
the kept record. Continuous columns are float64. Binary, ordinal, and count
columns are int64. The columns whose definitions allow a missing value
(`days_since_discharge` and the four PRO-CTCAE severity columns) are float64
with NaN. Disease-feature columns are named `{question_id}.{finding_name}`.
The oracle directory is for post-hoc evaluation only and never informs
generation. Stage 3 reads a corpus through a cache built by `python -m
oci.longitudinal.rich_cache prepare` (Stream C,
[longitudinal model](longitudinal_model.md)), which never opens `oracle/`.

The manifest's `measurement` block gives the contract's statistics for the
rendered notes of kept patients and for the plan:

- notes per patient, and words per note per type and over all notes (median,
  p10, p90, p99);
- words per patient;
- the LLM share of words;
- the composition shares (narrative, copied, imported);
- the QC pass rate per check, for first responses and for final responses;
- the kept fraction by planned note count (1–20, 21–40, 41–80, 81–150, 151+);
- acceptance flags for each target.

The manifest's `drop_rule` block gives each cohort's patients, drops, and drop
fraction, the overall drop fraction, and the kept fraction by planned note
count. When QC dropped more than 10% of any cohort's patients (the contract's
drop rule), `generate` writes no `manifest.json`: it writes the same content to
`drop_report.json` and exits with an error. There is no top-up of replacement
patients; each cohort renders its planned patients.

The manifest has no timestamps and no absolute paths. It lists the SHA-256 of
every output file, with the oracle files listed separately.

### Design

**Cohorts.** There is one cohort per train-split question of
`synthetic_data/designs/nemotron_5000.json.gz`: 80 questions across 17
cancers. Held-out questions are refused. Each cohort uses its question's
`cancer` and `icd10cm` and a fixed clinical profile per cancer: sex and age
mix, the workup study primary care orders (none when the biopsy comes first,
as for melanoma), the biopsy, the staging study, presenting symptoms, and the
chance of hepatic and marrow involvement.

Eight disease features are drawn from the note findings pooled over the
question's 50 designs: three pathology, three imaging, and two consultation
findings. They are ranked by the SHA-256 of the question ID and the finding
name. Findings are skipped when they name a treatment, outcome, drug,
procedure, generic comorbidity, symptom, or social item, or when their
prevalence is outside 0.05–0.90. A pathology or imaging report, or the
oncology consultation, states each feature's present or absent sentence
verbatim. A feature's state depends on the patient's latent burden through a
fixed loading derived from a hash. Notes never name the question's treatments
or outcome.

**Patients.** Each patient has latent burden, frailty, access, renal and
marrow reserve, hepatic and marrow involvement, portal and PRO engagement,
daily symptom paths, and MCAR noise multipliers. Latent access reaches the
record only through the documented barriers (transport, financial distress,
outside care) and the insurance tier.

Some history is only partly documented. Smoking status is stated for 78% of
patients, and pack-years for half of ever-smokers. Alcohol use is stated for
62%. The six-month weight-loss percentage on the consultation day appears in
the consultation for half of patients (when it is at least 2%). None of these
are documented columns. Weight loss of more than 5% over six months is
evaluated on each note's day from the latent weight path, so the functional
screens agree with the recorded weights; the documented `weight_loss` column
is its value on the day of the last oncology clinic note (the note the
documented ECOG comes from), since no note is written on the index day. A
history section that removing the study's terms leaves empty (an allergy list
whose only reaction is a study outcome) is left out of the note.
The home medication list is chosen by comorbidity from non-oncologic drugs, and
its length is `medication_count`.

**Timeline.** The diagnosis day is the day of the pathology report (the
tissue diagnosis). Questions about established disease (second-line,
relapsed, residual, and similar wording) place 70% of their patients'
diagnoses 150–335 days before the index; other questions place 35% there. The
remaining patients are newly diagnosed, with a lognormal lag (median 92 days,
45–190). The workup imaging report, which names no diagnosis, falls 3–14 days
before the diagnosis; the staging imaging report, which documents the imaging
features, 1–10 days after it. The consultation falls 4–21 days after the
staging report, and no later than day -22.

| Note type | Cadence |
|---|---|
| Primary care | 2–6 visits before the consultation, more around symptom onset; one orders the workup study (or refers for the biopsy) |
| Oncology progress | Planned first, about every 27 days from the consultation to the index (3–10), one in the last 10 days; hospital stays end before them |
| Telephone and portal, before the diagnosis | 0.22 per 30 days, scaled by MCAR noise and frailty |
| Telephone and portal, after the diagnosis | A patient rate of 2.65 per 30 days, scaled by burden, frailty, the SES barrier score, and MCAR noise and clipped to 2–8.5; times 0.55 at the diagnosis, rising to 1.15 at the index. With result notifications, the median patient has about 2.9 contacts per 30 days after the diagnosis and 0.3 before it |
| Result notifications | Follow 24% of outpatient lab days and 55% of imaging reports by 1–3 days, on a day with no other event |
| Emergency | Daily hazard driven by frailty, disease activity, symptoms, transport barrier, insurance tier 2, and MCAR noise; higher on fever days, the day after a triage call, and within 30 days of a discharge |
| Admission | Probability rises with frailty, activity, severity, and age. The stay lasts 1 day plus a negative binomial count whose mean grows from 2.8 days with frailty and disease activity, up to 24 days, and it ends before the next diagnostic, consultation, primary care, or progress visit |
| Inpatient progress | One per hospital day |
| Nursing | An intake, then up to four distress screens and symptom visits; a symptom visit is a lab-and-nurse visit before the final oncology visit |
| Social work | Poisson count rising with the SES barrier score, limited support, and help with daily activities (at most 4) |
| Interval imaging | 0–3 reports, at least 30 days apart |
| Lab-only draws | Between the diagnosis and the final oncology visit, at least 3 days apart |

Telephone reasons are drawn from the symptom paths and the documented
barriers:

- Symptom triage raises next-day emergency odds.
- Refill requests name a home medication.
- Scheduling calls are more frequent with a transport barrier.
- Financial calls are more frequent with financial distress or insurance
  tier 2.
- Portal messages are more frequent with portal engagement.

Telephone and portal contacts are distinct days. Contacts, nursing symptom
visits, social-work follow-ups, interval imaging, and lab-only draws avoid
emergency and hospital days, clinic visit days, and the diagnostic reports'
days.

Notes before the diagnosis day never mention the cancer. The cancer's ICD-10-CM
code appears on encounters only from that day.

The encounter modality follows the contract's rules: one outpatient encounter
per day with a primary care, oncology, or lab-only visit (same-day visits share
it), one emergency encounter per emergency visit, and one inpatient encounter
per stay on its discharge day. Imaging and pathology reports, nursing,
social-work, and telephone or portal notes add none.

**Modalities.** Lab values come from patient baselines, the disease course, acute
illness, a chronic creatinine drift (faster with low renal reserve), and AR(1)
noise. They are rounded to their reporting decimals. Infection markers rise on
fever days and decay over a stay admitted for fever.

There is one vital-sign event per clinical visit day. The values follow fever,
pain, dyspnea, anemia, and COPD, and the weight follows the weight-loss
trajectory. An emergency complaint's effect decays over the hospital days of
its stay. The examination's neck row reports palpable lymphadenopathy when a
present disease feature describes cervical or supraclavicular nodes.

About two thirds of patients answer PRO-CTCAE forms. Enrollment depends on
engagement and the SES barrier score. Enrolled patients answer at oncology
visits, and some also answer weekly at home. Home forms have 80% MCAR
completion and an informative dropout hazard that rises with symptoms and
frailty. Patients who are not enrolled have no forms.

**Composition.** Each note is a list of sections with one source each:

- Narrative sections are written by the LLM.
- Copied sections are value-free history sections (past medical, surgical,
  family, and social history; allergies; functional screen; social needs
  screen). They repeat the family's latest earlier section verbatim when its
  text is unchanged.
- Imported sections are built by code: lab tables with reference ranges and
  H/L flags, vital-sign blocks, the problem list, allergies, the medication
  list, review-of-systems and examination templates consistent with the
  documented findings, and boilerplate.

The note families are primary care, oncology, nursing, social work,
telephone, emergency, inpatient, and diagnostic.

Each note draws a lognormal whole-note target around its type's median. The
narrative gets the type's LLM share of that target. Optional code-built
sections and variants are added until the remaining budget is filled.

Each of 13 key lab results on a note's day goes to the narrative with
probability `1 - imported_lab_share`; the rest go to the imported table. A
narrative states numbers only as listed facts: lab values, ECOG, weight, the
weight-loss percentage, and a home temperature in a fever triage call. Every
number a note states equals the lab or vital-sign value recorded that day. The one exception is
a result notification, which restates the values of the draw it reports (1–3
days earlier).

**Prompts.** Each note is one request. The system message is constant: it
gives the rules and the output format. Each section starts with a `<<<key>>>`
line, and the response ends with `<<<end>>>`.

The user message starts with a stable per-patient prefix: a summary of the
documented facts (never the cancer) and the append-only record timeline, one
line per earlier note giving the gap, the note type, and a summary. Then come
the previous narrative of the same family, and this note's sections with word
targets, a purpose line, "Must state" facts, background facts, and value-free
and voice flags. Code-built sections are never sent. The purpose line lists
what a section covers where the writer would otherwise run short: a radiology
report's findings go region by region in the modality's reading order (each
region without a listed finding described as normal, no measurements), a
pathology report's gross and microscopic descriptions list their usual
elements, and social-work sections list the psychosocial domains, without
adding a medical diagnosis.

A repair appends the failed response and the list of problems. A fresh attempt
resends the original request with a new seed.

**QC.** The checks are deterministic:

- `structure`: every requested section exactly once, then `<<<end>>>`, and
  nothing outside the markers. A marker starts a line; one closed by two
  brackets (`<<<hpi>>`) and section text on the marker's line are accepted, and
  a leading heading that repeats the section's title (`Impression:`) is dropped,
  since the note already prints the title.
- `facts_present`: every listed fact appears in its section.
- `unlisted_values`, `vital_values`, `value_free_sections`: no unlisted lab,
  ECOG, weight, or weight-loss value, no vital-sign value, and no measurement
  in a value-free section.
- `pre_diagnosis_cancer`: before the diagnosis, no mention of cancer, stage,
  histology, or biomarkers in any section.
- `cancer_treatment`, `outcome_terms`, `oncologic_refill`, `calendar_dates`,
  `derived_scores`: no cancer treatment, study arm, study outcome, oncologic
  drug in a refill request, calendar date, or derived score in the narrative.
- `contradiction_findings`, `contradiction_conditions`,
  `contradiction_insurance`: no denied present finding, no affirmed absent
  condition (comorbidities, the frailty deficits including help with daily
  activities, the access barriers including outside care, and weight loss as
  of the note's day), and no other insurance. A negation covers its own
  clause and the comma-separated list it heads ("does not have diabetes,
  heart failure, or COPD"); a list item is at most four words with no
  negation, subject, or verb, and the mentioned item itself (less a predicate
  closing the whole list, such as "is documented") is a short noun phrase, so
  a clause after a negated lead ("is not married, lives alone"; "does not
  smoke, COPD is mild") counts as affirmed. "not" or "never" heads a list only
  before a verb of having or reporting, and "in no acute distress" heads none.
  Numbers with thousands separators ("1,250") are read as one value, and a
  labelled value ("Hemoglobin: 11.4") is read as that value.
- `phone_reason`: a telephone call addresses its typed reason, and no call
  other than a triage call gives emergency advice.
- `portal_voice`: portal messages are in the first person, without clinical
  abbreviations.
- `copied_verbatim`, `imported_exact`, `code_study_terms`: copied sections
  are value-free and match their source, imported tables and vital-sign
  blocks equal the structured modalities, and no title, header line, or
  imported or copied section names a study treatment or outcome term.
  Composition removes such terms from code-built text (a matching list item,
  else its sentence; a row or boilerplate variant left empty is dropped). These
  checks need no writer output and run before a patient's first request; a
  failure is a generator bug and stops generation (`CodeBuiltError`).

Each attempt allows up to `--max-repairs` repairs, and up to `--max-restarts`
fresh attempts follow. A patient is kept only when every note passes.

**Writer.** The writer speaks the OpenAI-compatible chat-completions protocol
over one or more base URLs. Patients are routed by ID, and a failed request
falls back to the next URL. The served model is read from each server's
`/models` list and recorded in the manifest.

The family guard accepts only gpt-oss, Nemotron, and Qwen. It always refuses
Claude and Inkling, on the requested name and on every served ID and root.

Thinking is off by default:

- Nemotron 3.5 uses NVIDIA's sampling profile (`nemotron_3_5_extra_body`,
  temperature 1.0).
- Other Nemotron and Qwen models get `chat_template_kwargs.enable_thinking =
  false`.
- gpt-oss gets `reasoning_effort: low`.

`--request-extra` is merged last. Each request carries a seed derived from the
corpus seed, patient, note, attempt, and repair. Responses are cached under the
SHA-256 of the writer identity (family, model, served root) and the request
body, so server URLs are not part of the key.

**Documented columns.** The values follow the contract's definitions:

- `ecog` is the value stated in the latest oncology consultation or progress
  note.
- An inpatient discharge is the encounter with CPT 99239.
- `anc_cv_180` uses the population standard deviation.
- "Outpatient visits" in `pro_completion_rate` are outpatient encounters.
- Every record has labs, vital signs, encounters, and a (possibly empty)
  PRO-CTCAE modality, so every generic column is computed for every patient.

### Running a pilot

1. Run `plan` on the pilot cohorts and confirm that every note type meets its
   targets.
2. Serve one accepted writer model. Run `generate` with
   `--patients-per-cohort` about 20% above 200, so that at least 200 patients
   per context are kept after QC drops.
3. Read `report`. The contract's acceptance needs, on the rendered notes of
   kept patients:
   - each type's median words within 15% of its target, and its p10 and p90
     inside its range;
   - each type's LLM share within 0.10 of its target;
   - the medians of notes and words per patient inside their ranges.

   The manifest's `acceptance` flags evaluate these on the pooled cohorts, and
   `min_patients_per_context` gives the smallest kept count.
4. If QC drops many long records, read `qc/*.jsonl` for the failing checks. A
   rerun with higher `--max-repairs` or `--max-restarts` needs a new
   `--output`, because the identity changes. Pass the first run's cache with
   `--cache-dir` to reuse its responses (its shard files, and the one-file-per-
   request layout `CACHE/KK/KEY.json` of earlier runs, are both read; new
   responses go to the shard files).

Simulation and composition take about 10 ms per patient. The fake writer takes
about 0.4 s per patient, most of it QC.

## Generating a bank of study designs

The longitudinal model uses the 5,000-design Nemotron bank by default. The generation record documents the cancer seeds, generated questions, feature counts, sampling settings, split assignment and exact offline replay. [Nemotron bank generation record](nemotron_design_bank.md) · [Frozen bank](../synthetic_data/designs/nemotron_5000.json.gz)

The smaller `design-bank` authoring command also supports custom question lists and compact designs. Each input question specifies a cancer, population, ICD-10-CM code, control regimen, treatment regimen, binary event, horizon in days and a split (`train` or `held_out`). Control maps to 0 and treatment to 1. Keep each question and all its variants in one split. [Example custom question list](../synthetic_data/designs/questions.json)

```bash
python -m synthetic_data.cli design-bank \
  --questions synthetic_data/designs/questions.json --variants-per-question 10 \
  --api-url http://172.24.216.113:8002/v1 --model RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8 \
  --output artifacts/designs/custom_bank.json
```

This custom authoring command caches completed requests beside its output. Increasing `--variants-per-question` at the same output path preserves existing designs. Use `--workers` for parallel requests.

The LLM chooses executable measurements from the observed history, invents binary chart findings specific to the clinical question, supplies a prevalence and a dated-note sentence for each possible state, and lists the permitted causal roles for each candidate. Measurement names encode their meaning. For example, `lab.platelets.change` is last minus first recorded platelet count and `pro.fatigue.interference.mean` averages recorded responses, including zeros. A completely unanswered PRO item uses its fixed simulation reference mean in the equation. The existing dated notes, encounters, labs, vitals and PROs provide the background patient history. Notes and diagnosis codes reflect the study population. The simulator places each authored finding in a pretreatment note independent of its role.

Materialize a study directly from a bank using the IDs and seeds printed by training:

```bash
python -m synthetic_data.cli longitudinal \
  --design-bank synthetic_data/designs/nemotron_5000.json.gz --design-id colon_q01_v001 \
  --dgp-seed 17 --seed 42 --dataset-size 64 --output-dir artifacts/designs/colon_example
```

Changing only the DGP seed varies roles and equations while preserving those patients' histories. Changing only the patient seed samples a new cohort under exactly the same equations. The Parquet contains the five histories, sampled treatment and outcome, measured and charted covariates, and oracle risks. The metadata contains the full design and the two study equations. Training can instead sample studies directly in memory. [Model training](longitudinal_model.md#studies-used-for-training)

The bank describes hypothetical studies. Numerical effects, note-finding prevalence and response curves are simulation assumptions. Across designs the background visit, physiology and questionnaire processes are shared. Within a design, colliding chart statements are deduplicated, wide designs cap active causal variables to a sparse subset (retaining the rest as distractors), equations are rescaled and intercept-calibrated across widths 3–100, and binary note findings couple to matching physiology or patient burden. When `--note-style llm` is enabled with a design, chart findings are injected before LLM note rendering so the writer integrates them into clinical prose.

## How a cohort is generated

The generator (`python -m synthetic_data.cli`) asks an LLM, served through any
OpenAI-compatible chat-completions endpoint, to design a data-generating process
(DGP) for a clinical question and then to write each patient's record. All
probabilities and outcomes are computed in Python from that DGP, so the truth
is exact.

1. **Variables.** The LLM proposes patient characteristics for the clinical
   question. Each is continuous or categorical and carries one or both roles:
   `confounder` or `effect_modifier`. When you request role counts, the
   generator keeps the first proposed variables that satisfy them. With
   `--num-instruments` or `--num-prognostic`, the confounder and total counts
   requested from the LLM grow by that many, and Python then gives the
   `instrument` or `prognostic` role to that many of the confounder-only
   variables, chosen with a seeded random draw (see [Causal roles](#causal-roles)).
2. **Equations.** The LLM writes a treatment equation and an outcome equation
   over the confounders; it never sees instrument or prognostic variables or
   proxies. Continuous terms are standardized (`(x − mean) / sd`), and
   categorical terms are 0/1 indicators for every level except the first listed
   level, which is the reference. The LLM's main coefficients are scaled by
   `main_coefficient_scale` (0.3) and its interactions by
   `interaction_coefficient_scale` (0.1). Python then adds:
   - the treatment main effect, `--treatment-effect`;
   - a treatment × term interaction for every effect-modifier term, with a
     coefficient drawn uniformly from (−1, 1), scaled by 0.1 and by
     `--modifier-strength`;
   - all pairwise confounder interactions in the treatment equation, drawn
     uniformly from (−1, 1) and scaled by 0.1;
   - a main term in the treatment equation for each instrument term, and in the
     outcome equation for each prognostic term and, with
     `--modifier-main-effects`, each effect-modifier-only term, each drawn
     uniformly from (−1, 1) and scaled by `main_coefficient_scale`.

   `--nonlinearity` reshapes the standardized value `z` of every continuous
   variable in the outcome main terms and the treatment interactions:
   `threshold` uses `1[z > 0]` and `quadratic` uses `z²`. The treatment equation
   and the pairwise interactions stay linear.
3. **Distributions.** The LLM supplies category proportions or a mean and
   standard deviation for each variable.
4. **Scaling.** Coefficients are rescaled so that the treatment linear predictor
   has standard deviation `--treatment-logit-std` and the outcome linear
   predictor `--outcome-logit-std` (both default to `--target-logit-std`; the
   outcome uses the larger of its standard deviations under the two
   treatments), estimated from 10,000 Monte Carlo draws. The treatment main
   effect is not rescaled.
5. **Calibration.** Intercepts are solved numerically so that the mean
   treatment probability equals `--target-treatment-rate` and the mean outcome
   probability under the comparator equals `--target-control-outcome-rate`.

For each patient, Python samples the characteristics (categorical levels from
the proportions; continuous values from a moment-matched log-normal when the
mean is positive, otherwise a normal distribution), computes the propensity
`e = σ(treatment predictor)`, and draws the treatment. A binary outcome is drawn
as Bernoulli(σ(outcome predictor)); a continuous outcome is the outcome
predictor plus normal noise with standard deviation `--outcome-noise-std`. The
true individual effect is the difference between the two potential outcomes:
`σ(lp₁) − σ(lp₀)` for binary outcomes (a risk difference) and `lp₁ − lp₀` for
continuous outcomes. If no variable has the effect-modifier role, the true
effect is the same for every patient.

**Text.** The LLM writes a timeline of 15 to 30 tagged clinical events that ends
before the treatment decision, given the patient's true characteristics. The
timeline never mentions the treatment or the outcome. Narrative events
(clinical notes, imaging, pathology, and NGS reports) are each expanded into a
full document. With `--structured-data`, encounter, hospitalization, laboratory,
and patient-reported-outcome events are rendered as fixed-format text blocks.
All documents are joined in date order with the note separator to form
`clinical_text`. A configurable fraction of drug mentions is replaced by brand
names or abbreviations (`--drug-perturbation-prob`). Timeline events state the
patient's age rather than a calendar date; only
[post-treatment dated notes](#post-treatment-dated-notes) assign dates.

## Causal roles

A variable's `roles` in `metadata.json` place it in the equations:

| Role | Treatment equation | Outcome equation |
|---|---|---|
| `confounder` | Main term | Main term |
| `effect_modifier` | None | Treatment interaction, plus a main term when modifier main effects are on |
| `confounder` and `effect_modifier` (dual role) | Main term | Main term and treatment interaction |
| `instrument` | Main term | None |
| `prognostic` | None | Main term |
| none | None | None |

A variable without a role (an unassigned variable in a re-equation, or a
[proxy](#near-duplicate-proxies)) enters no equation but still appears in the
patient's text. The design LLM tags only `confounder` and `effect_modifier`;
instrument and prognostic roles are always assigned in Python. With
overlapping role counts, the generator path already expresses dual roles:
`--num-confounders 4 --num-effect-modifiers 3 --num-features 6` gives exactly one
variable with both roles.

When both role counts are given and `--num-features` is omitted, the total is
their sum, so the two groups must be disjoint. For example, 5 confounders and
5 effect modifiers means 10 distinct variables with no dual-role variables.
The generator derives this allocation from the requested counts and spells
it out in the prompt, without fixed variable examples. If the returned
feature definitions or role counts fail validation, it makes up to three
feature-generation attempts (the initial request plus two repairs), sending
the rejected response and validation error back to the model. It stops with
the last validation error if all attempts fail. These retries are separate
from the LLM client's JSON parsing retries.

## Running the generator

A binary-outcome cohort with one confounder and one effect modifier, including
structured-data text:

```bash
python -m synthetic_data.cli \
  --api-url http://127.0.0.1:8000/v1 \
  --model MODEL \
  --clinical-question "Compare vinorelbine to gemcitabine for advanced/metastatic NSCLC." \
  --dataset-size 1000 \
  --num-confounders 1 \
  --num-effect-modifiers 1 \
  --structured-data \
  --output-dir ./synthetic_output/one_conf_one_mod
```

A continuous-outcome cohort with five confounders and three effect modifiers:

```bash
python -m synthetic_data.cli \
  --api-url http://127.0.0.1:8000/v1 \
  --model MODEL \
  --outcome-type continuous --outcome-noise-std 1.0 \
  --num-confounders 5 --num-effect-modifiers 3 \
  --dataset-size 5000 \
  --output-dir ./synthetic_output/continuous_example
```

A cohort whose notes leave values undocumented more often for lower values, and
that also has post-treatment dated notes:

```bash
python -m synthetic_data.cli \
  --api-url http://127.0.0.1:8000/v1 \
  --model MODEL \
  --num-confounders 5 --num-effect-modifiers 5 --structured-data \
  --documentation-rate 0.6 --documentation-mechanism mnar \
  --post-treatment-rate 0.8 --post-treatment-events toxicity,early_response \
  --dataset-size 1000 \
  --output-dir ./synthetic_output/mnar_post_treatment
```

`MODEL` is the model ID served at the endpoint. Output directories named
`synthetic_output*` are ignored by Git.

### Command-line options

**Scenario and causal structure**

| Option | Default | Meaning |
|---|---|---|
| `--config PATH` | none | JSON generation configuration, such as a saved `generation_config.json` (see [Configuration files](#configuration-files)) |
| `--clinical-question TEXT` | a metastatic ER+ breast cancer comparison | Treatment comparison the cohort represents. Treatment 1 is the first treatment it names |
| `--dataset-size N` | 500 | Number of patients |
| `--num-features N` | LLM chooses 8–12 | Total variables, not counting instruments, prognostic variables, or proxies. When omitted but a role count is given, it is the sum of the role counts |
| `--num-confounders N` | none | Variables with the confounder role |
| `--num-effect-modifiers N` | none | Variables with the effect-modifier role. A variable with both roles counts toward both |
| `--treatment-effect X` | 0.20 | Treatment main-effect coefficient: log odds for binary outcomes, outcome units for continuous outcomes. It is not the ATE, because effect-modifier interactions also contribute |
| `--target-treatment-rate P` | 0.5 | Mean treatment probability |
| `--target-control-outcome-rate P` | 0.5 | Mean outcome probability under the comparator |
| `--target-logit-std S` | 2.0 | Standard deviation of each linear predictor; smaller values push propensities toward 0.5 |
| `--enforce-positivity` | off | Clip every patient's propensity to `[--min-treatment-rate, --max-treatment-rate]` |
| `--min-treatment-rate P`, `--max-treatment-rate P` | 0.1, 0.9 | Clipping bounds used with `--enforce-positivity` |
| `--outcome-type` | `binary` | `binary` or `continuous` |
| `--outcome-noise-std S` | 1.0 | Noise standard deviation for continuous outcomes |
| `--seed N` | 42 | Random seed |

**Roles and equation shape**

| Option | Default | Meaning |
|---|---|---|
| `--num-instruments N` | 0 | Variables in the treatment equation only |
| `--num-prognostic N` | 0 | Variables in the outcome equation only |
| `--modifier-main-effects` | off | Give effect-modifier-only variables an outcome main term |
| `--nonlinearity` | `none` | `none`, `threshold`, `quadratic`, `hinge`, `saturating`, `sinusoidal`, `band`, `cubic`, or `mixed` (per-term shape) for continuous outcome main terms and treatment interactions |
| `--dgp-mode` | `parametric` | `parametric` (legacy), `interacting`, `subgroup`, `nonparametric` (RFF + rational), or `composite` |
| `--max-treatment-interactions N` | auto | Cap on pairwise confounder interactions in the treatment equation (exact enumeration up to 20 terms; bounded automatically for wider sets) |
| `--treatment-logit-std S`, `--outcome-logit-std S` | `--target-logit-std` | Standard deviation of each linear predictor separately |
| `--modifier-strength X` | 2.0 | Multiplier for the treatment × effect-modifier coefficients |

**Generation-time factors** (all off by default; see
[Generation-time factors](#generation-time-factors))

| Option | Default | Meaning |
|---|---|---|
| `--covariate-correlation R` | 0 | Exchangeable correlation of the copula's latent normals, in [0, 1) |
| `--documentation-rate P` | 1.0 | Probability that each value is given to the note writer; 1.0 gives every value |
| `--documentation-mechanism` | `mcar` | `mcar` (constant probability) or `mnar` (logistic in the standardized value) |
| `--documentation-mnar-slope X` | 1.0 | Slope of the MNAR logistic |
| `--documented-variables LIST` | all variables | Comma-separated variables under documentation control; the others are always documented |
| `--post-treatment-rate P` | off | Write post-treatment dated notes for this fraction of patients |
| `--post-treatment-events LIST` | `toxicity,early_response` | Comma-separated post-treatment events |
| `--post-treatment-regimen-mention-prob P` | 0.5 | Probability that a post-treatment note names the regimen |
| `--num-proxy-variables N` | 0 | Confounders that get a near-duplicate proxy variable |
| `--proxy-correlation R` | 0.9 | Latent correlation of each proxy with its confounder |

**Text**

| Option | Default | Meaning |
|---|---|---|
| `--min-events N`, `--max-events N` | 15, 30 | Events per patient timeline (minimum at least 5) |
| `--note-separator TEXT` | `"\n\n<new_note>\n\n"` | String placed between documents in `clinical_text` |
| `--drug-perturbation-prob P` | 0.3 | Probability of replacing a drug name with a brand name or abbreviation |
| `--structured-data` | off | Add encounter, hospitalization, laboratory, and patient-reported-outcome blocks |
| `--no-encounters`, `--no-labs`, `--no-hospitalizations`, `--no-pros` | off | Omit one structured-data block type |

**LLM endpoint and execution**

| Option | Default | Meaning |
|---|---|---|
| `--api-url URL` | `http://localhost:8000/v1` | OpenAI-compatible base URL |
| `--api-key KEY` | empty | API key, if the server requires one |
| `--model ID` | `openai/gpt-oss-120b` | Served model ID |
| `--max-tokens N` | 50000 | Output ceiling per request |
| `--num-workers N` | 40 | Concurrent patient threads |
| `--output-dir DIR` | `./synthetic_output` | Output directory |
| `--verbose`, `-v` | off | Debug logging |

**Saved DGP**

| Option | Default | Meaning |
|---|---|---|
| `--dgp-metadata PATH` | none | `metadata.json` of an existing cohort; see [Expanding a cohort from a saved DGP](#expanding-a-cohort-from-a-saved-dgp) |

**Optional extraction check.** After generation, the generator can ask the same
endpoint to extract each true variable back from `clinical_text`, as a check of
how recoverable the variables are from the text.

| Option | Default | Meaning |
|---|---|---|
| `--extract-features` (alias `--extract-confounders`), `--no-extract-features` | off | Run the extraction check |
| `--extraction-max-text-tokens N` | 100000 | Keep only the last N tokens of each record |
| `--extraction-max-completion-tokens N` | 5000 | Output ceiling per extraction request |
| `--extraction-batch-size N` | 10 | Progress-reporting batch size; requests are sent one at a time |
| `--reasoning-marker TEXT` | none | Marker that separates reasoning from the answer in responses |

The extraction check loads the tokenizer for `--model` from Hugging Face, so
`--model` must be a Hugging Face ID or a local path. It uses the command-line
endpoint, model, and key even when `--config` is given.

### Configuration files

`--config` loads a JSON file with the same fields as `generation_config.json`.
A command-line option overrides the file only when its value differs from the
option's default; the role, equation-shape, and generation-time factor options
override the file whenever they are given. `--output-dir` always comes from the
command line. A few settings exist only in the file:

| Field | Default | Meaning |
|---|---|---|
| `main_coefficient_scale` | 0.3 | Scale for the LLM's main-effect coefficients and the Python-drawn main terms |
| `interaction_coefficient_scale` | 0.1 | Scale for all interaction coefficients |
| `continuous_covariate_distribution` | `positive_lognormal` | `positive_lognormal` (log-normal when the mean is positive, otherwise normal) or `normal`. A configuration file without this key loads as `normal` |
| `note_types_to_expand` | clinical note, imaging, pathology, NGS reports | Event types expanded into full documents |
| `structured_data.pro_instruments` | `EORTC_QLQ_C30`, `PRO_CTCAE` | Patient-reported-outcome instruments |
| `llm.timeout` | 300 | Request timeout in seconds |
| `llm.api_base_urls` | none | List of equivalent endpoints used in rotation |

The command-line factor options correspond to the fields `num_instruments`,
`num_prognostic`, `modifier_main_effects`, `nonlinearity`,
`treatment_logit_std`, `outcome_logit_std`, `modifier_strength`,
`covariate_correlation`, `documentation_rate`, `documentation_mechanism`,
`documentation_mnar_slope`, `documented_variables_subset`,
`post_treatment_notes`, `num_proxy_variables`, and `proxy_correlation`. A file
without one of these fields uses its default. `post_treatment_notes` is `null`
(off) or an object:

```json
"post_treatment_notes": {
  "rate": 0.8,
  "events": ["toxicity", {"name": "early_response", "treatment_log_odds": 1.5}],
  "regimen_mention_prob": 0.5
}
```

Each event is a built-in name or an object with `name` and any of
`description`, `control_rate`, `treatment_log_odds`, `covariate`,
`covariate_log_odds`, `present`, and `absent` (the sentences the note writer
receives when the event did or did not occur). A name that is not built in
needs `description`, `control_rate`, `treatment_log_odds`, and
`covariate_log_odds`. Unknown keys are errors.

## Generation-time factors

These factors change what the LLM writes, so a corpus has them from the start;
re-equation keeps them as they are. A factor that is off changes no random draw
and no prompt, so a corpus generated with every factor off is the one the
generator writes without these options. Documentation flags and post-treatment
events use per-patient random streams keyed by `--seed`, so they leave the
characteristic, treatment, and outcome draws unchanged.

### Covariate correlation

With `--covariate-correlation R` (or any proxy), characteristics are drawn
from a Gaussian copula. Every variable has a standard-normal latent value, and
the latent values of any two variables have correlation `R` (one shared factor).
Continuous values keep their marginal distributions (normal, or the
moment-matched log-normal), so their correlation is `R` for normal variables and
somewhat lower for log-normal ones. A categorical variable takes the first level,
in its listed order, whose cumulative proportion exceeds the normal CDF of the
latent value, so its proportions are kept and later levels go with higher
latent values. The Monte Carlo draws for scaling and calibration use the same
copula.

### Documentation control

With `--documentation-rate P` below 1, each controlled variable's value is
given to the note writer with probability `P`, independently for each patient
and variable. `mcar` uses `P` for everyone. `mnar` uses
`σ(a + slope × s)`, where `s` is the standardized value (for a categorical
variable, its level index in listed order, standardized under the
proportions) and `a` is solved on 10,000 Monte Carlo draws so that the mean
probability is `P`; with a positive slope, higher values are documented more
often. `--documented-variables` limits the control to the named variables
(names come from the design, so this mainly suits a known variable such as
`age`); the others are always documented.

The timeline prompt lists only the documented values, followed by an
instruction not to state, estimate, or imply a value for any characteristic
that was not given, and its age rule allows histories that do not state the
age. The note-expansion prompt is told the same about characteristics the event
list does not give, and to report only biomarker results the event list gives.
The note writer can still write routinely recorded measurements, such as
laboratory panels, that it was not given; such values carry no information
about the true value. `patient_prompt` holds only the documented values, so the
optional extraction check parses no value for the others.

`true_<variable>__documented` (1 if the value was given to the note writer,
otherwise 0) is written for every variable, and `metadata.json` gets a
`documentation` block: the rate, mechanism, slope, controlled variables, MNAR
intercepts, oracle column names, and achieved rates.

### Post-treatment dated notes

`--post-treatment-rate P` (or a `post_treatment_notes` block) adds treatment-
caused events and notes written after treatment starts, to test what happens
when post-treatment text reaches the analysis.

- **Events.** For each event Python draws `Bernoulli(σ(logit(control_rate) +
  treatment_log_odds × T + covariate_log_odds × s))`, where `s` is the
  standardized value of one covariate: the configured `covariate`, or a
  seeded draw among the confounder-role variables. The built-in events are
  `toxicity` (a grade 3 or higher treatment-related toxicity; `control_rate`
  0.15, `treatment_log_odds` 1.0, `covariate_log_odds` 0.5) and
  `early_response` (an early objective tumor response; 0.25, 0.8, 0.5). The
  draw is `true_post_treatment_<event>`.
- **Dates.** The timeline carries no dates, so Python assigns them: the first
  event falls on a seeded day in 2012 to 2018, and each later event follows the
  previous one by the difference of the ages the events state, in years, less up
  to 90 days, or by 3 to 45 days when the stated age does not increase. Every
  pretreatment document takes its event's date. The timeline ends before the
  treatment decision and defines no decision date, so the
  [index date](glossary.md#index-date) is the day after the last timeline event
  (`index_date`).
- **Notes.** With probability `P` a patient gets one or two (equally likely)
  progress notes dated 7 to 90 days after the index date. The LLM receives the
  pretreatment timeline, the arm (the first or the second treatment named in the
  clinical question), each event's status, and, with probability
  `regimen_mention_prob` per note, an instruction to name the regimen;
  otherwise it is told to call it only the current regimen.

Outputs:

- `notes.parquet`, in the default format of
  [dated-notes input](configuration.md#notes) (`patient_id`, `note_date` as
  `YYYY-MM-DD`, `note_text`, `note_type`): one row per pretreatment document
  (its event type as `note_type`) and per post-index note (`clinical_note`);
- `index_date` in `dataset.parquet`;
- `clinical_text`, the pretreatment documents only;
- `clinical_text_with_post_treatment`, the pretreatment text with the post-index
  notes appended in date order;
- `true_post_treatment_<event>`, and a `post_treatment` block in
  `metadata.json` (rate, events with their covariates, achieved event rates,
  arm labels, note counts, file and column names).

To analyze the leaked text, point `columns.text` at
`clinical_text_with_post_treatment`. To analyze dated notes instead, use a
`notes` block with `path` set to `notes.parquet` and `index_date_column` set to
`index_date`, and set `columns.text` to a name the dataset does not have (the
dataset already has `clinical_text`); OCI then keeps only the notes dated before
the index date. Re-equation refuses these cohorts, because their post-index
notes depend on the original treatment.

### Near-duplicate proxies

With `--num-proxy-variables N`, Python picks `N` confounder-role variables (a
seeded draw), and the design LLM names and describes, for each, a distinct but
clinically related measurement that rises with it. The proxy's latent value is
`r × z + sqrt(1 − r²) × e`, where `z` is the confounder's latent value and
`r = --proxy-correlation`; its marginal distribution comes from the LLM's
summary statistics. A proxy has no role and enters no equation; it appears in
the text like any other characteristic, has its own `true_<proxy>` column, and
carries `proxy_of` in `features` (also listed under `proxies` in
`metadata.json`).

## Re-equation

Re-equation writes a cohort with the same text and true characteristics as a
source cohort, but with treatment and outcome recomputed from equations drawn
in Python for a scenario. It makes no LLM request.

```bash
python -m synthetic_data.cli reequation \
  --source ./synthetic_data/example_synthetic_datasets/five_confounders_five_effect_modifiers_nsclc_with_structured \
  --scenario scenario.json --size 1000 --seed 1 \
  --output-dir ./synthetic_output/reequated/s1_seed1
```

The same operation is `synthetic_data.reequation.reequation_cohort(source_dir,
scenario, *, size, seed, output_dir)`, which returns the output directory.

| Option | Meaning |
|---|---|
| `--source DIR` | Source cohort with `dataset.parquet`, `metadata.json`, and `generation_config.json` |
| `--scenario FILE` | Scenario JSON (below) |
| `--size N` | Patients to keep, drawn without replacement; omitted keeps every patient. A size larger than the source is an error |
| `--seed S` | Random seed (required) |
| `--output-dir DIR` | Output directory |

### Scenario JSON

Every key except `name` is optional; an omitted key takes the generator's
default, and the outcome type (binary or continuous) comes from the source.

```json
{
  "name": "instruments_and_prognostic",
  "roles": {"confounder": 3, "effect_modifier": 2, "dual_role": 1, "instrument": 2, "prognostic": 2},
  "role_assignment": "random",
  "modifier_main_effects": true,
  "nonlinearity": "none",
  "treatment_logit_std": 1.5,
  "outcome_logit_std": 2.0,
  "treatment_effect": 0.2,
  "modifier_strength": 2.0,
  "unmeasured_confounders": 0,
  "unmeasured_strength": 1.0,
  "target_treatment_rate": 0.5,
  "target_control_outcome_rate": 0.5,
  "outcome_noise_std": 1.0
}
```

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Scenario name |
| `roles` | the source's roles | Disjoint groups `confounder`, `effect_modifier`, `dual_role` (both roles), `instrument`, and `prognostic`, each an integer count, a `{"min": lo, "max": hi}` seeded count range (e.g., `{"min": 5, "max": 50}`), or a list of variable names |
| `role_assignment` | `random` | `random`: lists are fixed first, then counts (or ranged counts) are drawn with a seeded RNG from the remaining variables in the group order above. `named`: every group must be a list |
| `modifier_main_effects` | `false` | Give effect-modifier-only variables an outcome main term |
| `nonlinearity` | `none` | `none`, `threshold`, `quadratic`, `hinge`, `saturating`, `sinusoidal`, `band`, `cubic`, or `mixed` (per-term shapes) for continuous outcome main terms and treatment interactions |
| `treatment_nonlinearity` | `none` | Optional 1-D nonlinearity shape for continuous terms in the treatment equation |
| `dgp_mode` | `parametric` | Optional complexity preset: `parametric` (legacy), `interacting`, `subgroup`, `nonparametric`, or `composite` |
| `max_treatment_interactions` | auto | Optional cap on pairwise confounder interactions in the treatment equation (exact up to 20 confounder terms; bounded automatically for wider high-dimensional sets) |
| `outcome_interactions` | `0` | Count or `{"min": lo, "max": hi}` range of centered 2-way/3-way baseline outcome interactions (`C × C`, `C × P`, `P × P`) |
| `hte_interactions` | `0` | Count or `{"min": lo, "max": hi}` range of centered 2-way/3-way treatment-effect interactions (`M × M`, dual-role `C × M`) |
| `pure_epistatic_hte` | `false` | When `true`, omits 1-D linear `treatment_interactions` so all HTE comes from centered higher-order interactions, subgroup rules, or non-parametric blocks |
| `subgroup_rules` | `null` | Optional `{"treatment": k, "outcome": k, "hte": k, "min_depth": 2, "max_depth": 3, "soft_slope": null}` multi-way decision-tree / biomarker conjunction rules |
| `rff_components` | `null` | Optional `{"treatment": m, "outcome": m, "hte": m, "lengthscale": 1.15, "max_terms": 16}` Bochner Random Fourier Feature GP surfaces |
| `rational_terms` | `null` | Optional `{"treatment": k, "outcome": k, "hte": k}` bounded rational/ratio interaction terms |
| `effect_scale` | `log_or` | Binary-outcome effect scale: `log_or` (default logistic) or `risk_difference` |
| `component_weights` | `null` | Optional relative weights `{"linear", "interaction", "subgroup", "rff", "rational"}` before final logit-SD rescaling |
| `balance_hte_scale` | auto | Automatically balances HTE vs baseline scale across asymmetric/wide confounder & modifier counts (off by default for legacy small parametric scenarios) |
| `treatment_logit_std`, `outcome_logit_std` | 2.0 | Standard deviations of the linear predictors |
| `treatment_effect` | 0.2 | Treatment main-effect coefficient |
| `modifier_strength` | 2.0 | Multiplier for the treatment interaction coefficients (`0.0` yields strictly zero HTE across all HTE blocks) |
| `unmeasured_confounders` | 0 | Number of unmeasured confounders U (always enter linearly so Gauss-Hermite sensitivity bounds remain exact) |
| `unmeasured_strength` | 1.0 | Size of U's coefficients relative to the measured confounders |
| `target_treatment_rate`, `target_control_outcome_rate` | 0.5, 0.5 | Calibration targets |
| `outcome_noise_std` | 1.0 | Noise standard deviation for continuous outcomes |

### Wide-feature synthetic corpora (10 to 150+ features)

To stress-test variable or high-dimensional DGPs (such as `S12a` with 5–50 confounders and 5–50 effect modifiers, or `S12b` with 50 + 50 active variables) without waiting for LLM note generation over 120 variables, use the deterministic wide-corpus generator:

```bash
python -m synthetic_data.cli wide-corpus \
  --clinical-context myeloma \
  --num-patients 5000 --num-features 120 --seed 42 \
  --output-dir ./synthetic_output/wide_myeloma_120
```

Available `--clinical-context` profiles (each providing 120 distinct, disease-authentic features — 64 shared core labs/vitals/PROs/utilization plus 56 context-specific biomarkers, staging, genomics, organ physiology, and prior therapies): `nsclc`, `myeloma`, `hcc`, `mcrc`, `breast_er_pos`, and `mcrpc`.

This writes a standard re-equation-ready source directory (`dataset.parquet`, `metadata.json` with `scenario: null`, `generation_config.json`) with block-correlated Gaussian-copula covariates and deterministic pretreatment clinical notes, ready for `python -m synthetic_data.cli reequation` or `python scripts/benchmark.py materialize --scenarios S12a --generated ./synthetic_output/wide_myeloma_120`.

Unknown keys, unknown variable names, a variable in two groups, a proxy given a
role, and counts larger than the unassigned variables are errors. Variables left
unassigned get no role and stay in the text.

### Equations, U, and calibration

All coefficients are drawn in Python, the way the generator draws its own terms:
each main term `uniform(−1, 1) × main_coefficient_scale` and each interaction
`uniform(−1, 1) × interaction_coefficient_scale` (scales from the source's
`generation_config.json`). The treatment equation has confounder and instrument
main terms and the pairwise interactions of confounder terms from different
variables; the outcome equation has confounder and prognostic main terms,
modifier main terms when requested, the treatment main effect, and a treatment
interaction for every effect-modifier term, multiplied by `modifier_strength`.
`nonlinearity` applies as in generation.

Each unmeasured confounder `u_1`, `u_2`, … is a standard-normal variable drawn
in Python. It never appears in any text, which is copied unchanged from the
source. It enters both equations with coefficient ± `unmeasured_strength` times
the root mean square of that equation's measured confounder coefficients (a
random sign per equation); its values are in `true_u_<k>`.

The equations are then rescaled to the two standard deviations and the
intercepts calibrated to the targets with the generator's Monte Carlo procedure
(10,000 draws each), except that the draws are rows of the source cohort drawn
with replacement, with standard-normal U, rather than draws from the summary
statistics, so the targets hold for the covariates actually present. Treatment
and outcome are then drawn for every source patient. The equations depend only
on the source, the scenario, and the seed: subsamples drawn with one seed are
nested (every patient of a smaller size is in the larger one, with the same U,
treatment, and outcome), and repeating a call reproduces the cohort exactly.

### Outputs and refusals

The output directory holds:

| File | Content |
|---|---|
| `dataset.parquet` | Every source column, rows in source order; `treatment_indicator`, `outcome_indicator`, and the true probability and effect columns recomputed (the full set for the outcome type, see [Output files and columns](#output-files-and-columns)); plus `true_u_<k>` |
| `metadata.json` | Features with the scenario's roles, the role lists, the equations, `unmeasured_confounders` (`name`, `coefficients` for `treatment` and `outcome`, `oracle_column`), the resolved `scenario`, the source's `documentation` block, `post_treatment: null`, a `reequation` block (source, seed, size, scales, achieved Monte Carlo rates), and the dataset statistics |
| `reequation_manifest.json` | The source path and the SHA-256 of its three files, the scenario as given and resolved, the size, the seed, the code version and module hashes, and the SHA-256 of the outputs |
| `generation_config.json` | A byte copy of the source's |

Re-equation fails closed, before writing anything, on a source with
post-treatment notes (a `post_treatment` block,
`clinical_text_with_post_treatment`, a `true_post_treatment_*` column, or a
`notes.parquet`), a source without a `true_<variable>` column for every feature
in its metadata (or with values outside a variable's categories), a source that
is itself a re-equation output, and an invalid scenario, size, or seed. An
output directory that already holds the same re-equation (same source hashes,
scenario, size, seed, and code) is returned as is; one that holds anything else
is an error.

**Sources.** The bundled
`five_confounders_five_effect_modifiers_nsclc_with_structured` cohort (1,000
patients, ten `true_<variable>` columns) is a ready source for sizes up to
1,000. It was generated before category labels were matched across Unicode
hyphen spellings, so `prior_platinum_therapy` never takes the level
"First‑line" (written with U+2011): that level's indicator is always 0, and the
cohort's 1,000 patients split among None, Adjuvant, and Multiple. For larger
sizes, first expand the source with
[a saved DGP](#expanding-a-cohort-from-a-saved-dgp) (which samples every level),
then re-equate the expansion.

## Output files and columns

A generation run writes these files to the output directory:

| File | Content |
|---|---|
| `generation_config.json` | Resolved generation settings, written before generation starts |
| `dgp_design.json` | The DGP designed for this run and the settings it depends on; a resumed run reuses it instead of designing another |
| `checkpoint.json` | Completed patients, used to resume an interrupted run |
| `dataset.parquet` | One row per patient |
| `metadata.json` | The DGP: variables, roles, equations, distributions, and summary statistics of the generated cohort |
| `notes.parquet` | With post-treatment notes: every document with its date (see [Post-treatment dated notes](#post-treatment-dated-notes)) |
| `dataset_with_extraction.parquet`, `dataset_with_extraction.metrics.json` | Present when the extraction check runs |

`generation_config.json` and `metadata.json` never store the API key.

`metadata.json` holds `features` (each with `roles`, and `proxy_of` for a
proxy), the role lists `confounders`, `effect_modifiers`, `instruments`, and
`prognostic_variables` (a dual-role variable is in the first two), `proxies`,
`treatment_equation`, `outcome_equation` (with `nonlinearity` and
`nonlinear_terms` when the shape is not linear), `summary_statistics`,
`unmeasured_confounders` (empty for a generated cohort), `scenario` (`null` for
a generated cohort), `documentation` and `post_treatment` (`null` when off), and
`dataset_statistics`.

Columns of `dataset.parquet`:

| Column | Content |
|---|---|
| `patient_id` | Integer identifier, 0 to N − 1 |
| `clinical_text` | The patient's documents, joined in date order |
| `treatment_indicator` | 0 or 1 |
| `outcome_indicator` | 0 or 1 for binary outcomes; a real number for continuous outcomes |
| `num_notes` | Number of documents in `clinical_text` |
| `patient_prompt`, `event_timeline` | The characteristics given to the note writer as text, and the generated timeline |
| `true_treatment_prob` | True propensity `e(X)` |
| `true_y0`, `true_y1` | True expected outcome under comparator and under treatment (probabilities for binary outcomes) |
| `true_ite` | `true_y1 − true_y0`, on the outcome scale |
| `true_outcome_prob`, `true_y0_prob`, `true_y1_prob`, `true_ite_prob` | Binary outcomes only: the outcome probability at the observed treatment, and probability-scale copies of the three columns above |
| `true_<variable>` | True value of each generated variable, proxies included |
| `true_<variable>__documented` | With documentation control: 1 if the value was given to the note writer |
| `true_post_treatment_<event>` | With post-treatment notes: whether the event occurred |
| `index_date`, `clinical_text_with_post_treatment` | With post-treatment notes: the index date and the text with post-index notes appended |
| `true_u_<k>` | Re-equation only: each unmeasured confounder |

There is no `split` column. The workflow assigns folds itself.

`patient_prompt` and `event_timeline` contain the true characteristics in text
form but are not oracle-prefixed. Do not point `--text-column` at either of
them.

Rerunning the same command resumes an interrupted generation: the DGP is read
from `dgp_design.json` and completed patients from `checkpoint.json`. The run
stops with an error if the generation settings changed (anything other than
`output_dir`, `dataset_size`, or LLM connection settings) or if a checkpointed
patient does not match its re-sampled characteristics; use an empty output
directory for different settings. `--seed` fixes each patient's sampled
characteristics, documentation, and post-treatment events for a given DGP
regardless of `--num-workers`; the LLM-designed DGP and the generated text are
not seeded.

## Expanding a cohort from a saved DGP

To generate more patients from an existing cohort's causal process, pass its
configuration and metadata:

```bash
python -m synthetic_data.cli \
  --config ./synthetic_data/example_synthetic_datasets/five_confounders_five_effect_modifiers_nsclc_with_structured/generation_config.json \
  --dgp-metadata ./synthetic_data/example_synthetic_datasets/five_confounders_five_effect_modifiers_nsclc_with_structured/metadata.json \
  --api-url http://127.0.0.1:8000/v1 \
  --model MODEL \
  --dataset-size 10000 \
  --num-workers 32 \
  --output-dir ./synthetic_output/five_conf_five_mod_10000
```

The variables, distributions, equations, and calibrated intercepts are loaded
from `metadata.json` and kept exactly; nothing is recalibrated. The run samples
a separate cohort (`patient_id` 0 to N − 1) and writes text for it; it
does not append to the original rows. Every setting in the source
configuration except `dataset_size`, `output_dir`, `llm`, and `seed` must match
the configuration you pass, which is why `--config` should point to the source
cohort's `generation_config.json`; a factor setting the source configuration
lacks must keep its default. The model and endpoint can differ from the ones
that generated the source. Expansion refuses documentation control and
post-treatment notes, which change how the text is written, and refuses a
re-equation output as its source: expand the source corpus, then re-equate the
expansion.

The bundled cohorts were generated with normal draws for continuous variables
(some laboratory values are negative), and their `generation_config.json` files
set `"continuous_covariate_distribution": "normal"`, so expansions reproduce
those distributions. A saved configuration without the key is treated as
`normal`.

Saved-DGP expansion is designed for long runs:

- Each timeline, document, and completed patient is checkpointed under
  `patients/` and `requests/`; rerunning the same command resumes. The worker
  count and endpoint may change between attempts; any other change to the
  settings, the source metadata, or the generator code makes the run refuse to
  resume in that directory.
- Each request is tried three times. Truncated responses are rejected rather
  than stored as partial records, and the run stops after ten patients fail.
- **General LLM response normalization & timeline parsing (`synthetic_data/llm_client.py`,
  `synthetic_data/generator.py`):** All `LLMClient` calls automatically strip closed
  reasoning blocks (`<think>...</think>`, `<reasoning>...</reasoning>`,
  `<|channel>thought...<channel|>`). Structured JSON callers (`LLMClient._parse_json`,
  `paraphrase_bank.py`, `nemotron_bank.py`, `cli.py`) share `parse_json_response`
  (`json.JSONDecoder.raw_decode` scanning with fence/commentary handling). Plain-text
  clinical note callers share `NOTE_OUTPUT_FORMAT` and `unwrap_plain_text_document`
  (unwrapping accidental Markdown fences or single-document JSON wrappers like
  `{"note": "..."}` while letting `_clinical_document` reject multi-field JSON dumps).
  Event-timeline parsing (`_parse_event_timeline`) accepts raw `<tag>` lines, Markdown
  fences/bullets, optional closing tags, JSON dict arrays, single-key event dicts, and
  JSON string arrays (`{"events": ["<demographics> ...", "<clinical_note> ..."]}` commonly
  emitted by Nemotron 3.5).
- **Multi-cancer Nemotron-120B benchmark generator (`scripts/generate_multicancer_complex_benchmarks.py`):**
  Generates both Part 1 (six held-out wide `P = 99–100` longitudinal Full-LLM cohorts across
  myeloma, glioma, bladder, endometrial, breast, and cervical cancer, auto-re-equated into
  `artifacts/llm_eval_cohorts_complex`) and Part 2 (120-feature 2-stage LLM clinical prose
  corpora across myeloma, HCC, mCRC, and ER+ breast cancer under
  `/data1/ken/pcori_dev/oci_bench_complex/corpora`).
- An exclusive lock (`.generation.lock`) prevents two processes from writing
  the same directory.
- In addition to `dataset.parquet` and `metadata.json` (which records the
  source DGP and a `generation_status`), the directory holds
  `generation_manifest.json`, `patient_scaffold.parquet`,
  `scaffold_sha256.json`, and `progress.json`. The API key is not stored.

Cohorts with 10,000 or more patients placed under
`synthetic_data/example_synthetic_datasets/` should use a directory name
containing `_10000`, which Git ignores.

## Bundled cohorts

Both bundled cohorts are in `synthetic_data/example_synthetic_datasets/`. They
compare vinorelbine with gemcitabine for advanced or metastatic NSCLC, have
binary outcomes, include structured-data text, and were generated with seed 42.

| | One confounder, one modifier | Five confounders, five modifiers |
|---|---|---|
| Directory | `one_confounder_one_effect_modifier_nsclc_with_structured/` | `five_confounders_five_effect_modifiers_nsclc_with_structured/` |
| `run_synthetic.sh` name | `one_conf_one_mod` | `five_conf_five_mod` |
| Patients | 1,000 | 1,000 |
| Confounders | age | age, sex, ECOG performance status, creatinine clearance, prior platinum therapy |
| Effect modifiers | PD-L1 expression (<1%, 1–49%, ≥50%) | histology, EGFR mutation status, baseline neutrophil-to-lymphocyte ratio, brain metastases, baseline hemoglobin |
| Treated fraction | 0.487 | 0.521 |
| Outcome rate | 0.544 | 0.449 |
| Mean (SD) of `true_ite_prob` | 0.063 (0.163) | −0.074 (0.181) |
| Empty `clinical_text` | 1 patient | 5 patients |

Records average about 52,000 characters (maximum about 130,000) and 19
documents per patient.

Each directory contains `dataset.parquet`, `generation_config.json`,
`metadata.json`, and the extraction-check files
`dataset_with_extraction.parquet` and `dataset_with_extraction.metrics.json`.
The bundled `dataset.parquet` files carry the probability-scale oracle columns
(`true_treatment_prob`, `true_outcome_prob`, `true_y0_prob`, `true_y1_prob`,
`true_ite_prob`) and `true_<variable>` columns, but not `true_y0`, `true_y1`, or
`true_ite`. The evaluators therefore use `true_ite_prob` for these cohorts. In
`dataset_with_extraction.parquet`, the `true_<variable>` columns are parsed from
`patient_prompt`, so continuous values are rounded.

In the five-confounder cohort, `prior_platinum_therapy` never takes
"First‑line" (written with U+2011 in the variable definition): the cohort was
generated before category labels were matched across hyphen spellings, so that
level was never sampled. Its patients split among None (465), Adjuvant (393),
and Multiple (142). The cohort's re-equations inherit this; see
[Outputs and refusals](#outputs-and-refusals).

To run the full workflow on a bundled cohort, see the
[README](../README.md) and the `run_synthetic.sh` section of
[Configuration](configuration.md#the-synthetic-launcher-run_syntheticsh).

## Oracle-safe evaluation

Oracle columns are any columns whose names start with `true_`, `oracle_`, or
`ground_truth`. The workflow drops them before Stage 1, and Stage 2 refuses
prediction files that contain them. They are joined to results only after the
predictions are written and hashed. The documentation, post-treatment, and
unmeasured-confounder columns (`true_<variable>__documented`,
`true_post_treatment_<event>`, `true_u_<k>`) follow the same rule.

**Stage 2.** When the dataset contains an oracle effect column, Stage 2
evaluates its frozen per-patient predictions (`estimated_cate` in
`stage2/cross_fitted_predictions.csv`) after all modeling is complete. It uses
`true_ite` when present, otherwise `true_ite_prob` for binary outcomes; a
continuous-outcome dataset with only `true_ite_prob` is reported as not
evaluable. It writes:

- `stage2/posthoc_oracle_ite_metrics.json`: overall and per-fold Pearson and
  Spearman correlations, mean absolute error, root mean squared error, ATE bias,
  and standard deviations of true and estimated effects;
- `stage2/posthoc_predictions_with_oracle_ite.csv`: the predictions joined to
  the oracle column;
- the two correlations, copied into `stage2/causal_estimate.json`.

For datasets without oracle columns the metrics file records that evaluation is
unavailable.

**Stage 1.** `oci-evaluate-stage1` compares each frozen Stage 1 architecture
with the oracle columns. It hashes and loads all Stage 1 evidence, score,
split, and timing files before it reads the dataset, and it never fits or
selects a model.

```bash
oci-evaluate-stage1 --run-dir OUTPUT_DIR --architectures all
```

| Option | Default | Meaning |
|---|---|---|
| `--run-dir DIR` | required | Workflow output directory (must contain `run_config.json`) |
| `--dataset PATH` | `dataset` from `run_config.json` | Dataset with oracle columns |
| `--metadata PATH` | `metadata.json` beside the dataset, if present | DGP metadata, used for variable names |
| `--architectures LIST` | every architecture in the run | Comma-separated names, or `all` |
| `--output-dir DIR` | `OUTPUT_DIR/evaluation/stage1` | Where results are written |
| `--null-draws N` | 200 | Random-chunk null draws per architecture and context for lexical recall; 0 disables the null |

It reads `stage1_architectures/` when present; otherwise it builds that view
from the handoff and writes it into the run directory. On outer held-out rows
it reports, for each architecture, how strongly its scores associate with each
`true_<variable>` (absolute Spearman correlation or one-versus-rest AUC), how
strongly its effect scores correlate with `true_ite` (or `true_ite_prob` for
binary outcomes), nuisance discrimination, matching coverage where relevant,
and a normalized R-loss gain. The embedding architectures are scored on the
directions handed to Stage 2. It also reports lexical recall of each true
variable's name in the evidence, compared in each discovery context with
random text windows of the same number and length drawn from that context's
training rows, inner-fold stability, and the Stage 1 wall time of each
architecture. Association metrics take the best value over an architecture's
score columns and ignore sign. The outputs are `metrics.jsonl`,
`architectures/<architecture>/metrics.jsonl`, `comparison.csv`,
`lexical_recovery_null.csv`, `timing.csv`, `summary.json`, and
`evaluation_manifest.json` (input hashes and the oracle columns used); see
[Stage 1 architectures](stage1_architectures.md#outputs) for their contents.
Rows are aligned by position, so evaluate with the same dataset file the run
used. See
[Stage 1 architectures](stage1_architectures.md) for what each architecture
produces.

**Attribution and ablation.** `oci-evaluate-attribution --oracle` hashes the
frozen Stage 2 artifacts it reads before it loads the oracle columns, then
measures which `true_<variable>` columns the selected Stage 2 variables
recover by held-out R² and credits each recovery to the Stage 1 architectures
behind the variable. `scripts/ablate_stage1_architectures.py compare --oracle`
reports the same recovery for each leave-one-architecture-out rerun. See
[Stage 1 architectures](stage1_architectures.md#attribution-and-ablation).

**Benchmarks.** `scripts/benchmark.py` re-equates a source cohort into one
cohort per benchmark scenario, size, and seed, writes the workflow
configurations, and compares the finished runs with these oracle columns under
the same hash-first rule; see [Benchmarks](benchmarks.md), which also covers
using the bundled five-confounder cohort as a re-equation source.

**Standalone `oci run`.** The explicit-feature workflows write
`applied_inference/posthoc_oracle_metrics.json` under the same rules; see
[Optional extensions](optional_extensions.md#outputs).
